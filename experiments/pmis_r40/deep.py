"""R40 network trainer: the frozen R7-C6 training mechanics, returning LOGITS on scored and clean-validation trials.

`train_logits` reproduces models.deep_group.train_generic step for step (same grouped model classes, per-pair
initialisation, per-pair row order, per-pair shared dropout masks, Adam, per-model batch-mean loss, per-epoch evaluation
and the same minimum-validation-loss selection rule), so that with weight_decay = 0 its correct-class probabilities equal
the frozen function's bit for bit (tests/test_r40_deep.py). The frozen module is imported, never edited. Two things are
added: (i) the function keeps the two-class logits on the scored trials AND on the clean validation set at both
read-outs, which the archived R7-C6 outputs do not contain; (ii) an optional decoupled weight decay (AdamW) on the
convolution and dense weight tensors (not on batch-normalisation parameters or biases), used only by the predeclared
candidate low-response recipes. Adam and AdamW are element-wise, so grouping stays an implementation device.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models.deep_group import EEGNetG, GroupShallow, draw_masks

MODEL_CLASSES = {"EEGNet": EEGNetG, "Shallow": GroupShallow}
DECAY_PARAMS = {"EEGNet": ("conv1.weight", "dw.weight", "sep_dw.weight", "sep_pw.weight", "fc_w"),
                "Shallow": ("w_time", "w_spat", "fc_w")}


def _optimizer(model, model_name: str, lr: float, weight_decay: float):
    if weight_decay == 0.0:
        return torch.optim.Adam(model.parameters(), lr=lr)  # exactly the frozen recipe
    named = dict(model.named_parameters())
    decay = [named[k] for k in DECAY_PARAMS[model_name]]
    rest = [p for k, p in named.items() if k not in DECAY_PARAMS[model_name]]
    return torch.optim.AdamW([{"params": decay, "weight_decay": float(weight_decay)},
                              {"params": rest, "weight_decay": 0.0}], lr=lr)


@torch.no_grad()
def _logits(model, X, idx, chunk=32):
    model.eval()
    it = torch.as_tensor(idx, device=X.device, dtype=torch.long)
    out = []
    for i in range(0, it.numel(), chunk):
        xb = X[it[i:i + chunk]][:, None].expand(-1, model.M, -1, -1)
        out.append(model(xb).permute(1, 0, 2))
    model.train()
    return torch.cat(out, dim=1)  # (M, n, 2)


def train_logits(model_name: str, X, y, rows, pair_of, pair_seeds, group_seed, device, score_idx, val_idx,
                 epochs: int = 100, bs: int = 64, lr: float = 1e-3, weight_decay: float = 0.0) -> dict:
    """rows: (M, n_rows) dataset indices per arm; val_idx: clean validation trials (never in rows).

    Returns, at the final epoch and at each model's minimum-validation-loss epoch: the decision logit z = l_1 - l_0 on
    the scored and validation trials (float64 of the float32 difference), the float32-softmax correct-class probability
    on the scored trials (the archived R7-C6 quantity), the selected epoch and the validation losses."""
    cls = MODEL_CLASSES[model_name]
    M, n_rows = rows.shape
    P = len(pair_seeds)
    C, T = X.shape[1], X.shape[2]
    model = cls(M, C, T).to(device)
    for p_idx, s in enumerate(pair_seeds):
        torch.manual_seed(int(s))
        single = cls.make_single(C, T)
        for m in np.flatnonzero(pair_of == p_idx):
            model.load_single(int(m), single)
    opt = _optimizer(model, model_name, lr, weight_decay)
    rows_t = torch.as_tensor(rows, device=device, dtype=torch.long)
    pair_t = torch.as_tensor(pair_of, device=device, dtype=torch.long)
    gens = [torch.Generator(device="cpu").manual_seed(int(s) + 7_919) for s in pair_seeds]
    mgen = torch.Generator(device=device).manual_seed(int(group_seed))
    ys = y[torch.as_tensor(score_idx, device=device)]
    yv = y[torch.as_tensor(val_idx, device=device)]
    best_loss = torch.full((M,), float("inf"), device=device)
    best_epoch = torch.zeros(M, dtype=torch.long, device=device)
    best_p = torch.zeros(M, len(score_idx), device=device)
    best_ls = torch.zeros(M, len(score_idx), 2, device=device)
    best_lv = torch.zeros(M, len(val_idx), 2, device=device)
    model.train()
    for ep in range(epochs):
        perms = torch.stack([torch.randperm(n_rows, generator=g) for g in gens]).to(device)
        order = torch.gather(rows_t, 1, perms[pair_t])
        for i in range(0, n_rows, bs):
            idx = order[:, i:i + bs]
            B = idx.shape[1]
            if B < 2:
                continue
            logits = model(X[idx].permute(1, 0, 2, 3), draw_masks(model, B, P, mgen, device), pair_t)
            loss = F.cross_entropy(logits.permute(1, 2, 0), y[idx], reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.max_norm()
        lv = _logits(model, X, val_idx)
        pv = torch.softmax(lv, dim=-1)
        vloss = -torch.log(torch.gather(pv, 2, yv[None, :, None].expand(M, -1, 1))[..., 0].clamp_min(1e-12)).mean(1)
        ls = _logits(model, X, score_idx)
        pc = torch.gather(torch.softmax(ls, dim=-1), 2, ys[None, :, None].expand(M, -1, 1))[..., 0]
        better = vloss < best_loss
        best_loss = torch.where(better, vloss, best_loss)
        best_epoch = torch.where(better, torch.full_like(best_epoch, ep + 1), best_epoch)
        best_p = torch.where(better[:, None], pc, best_p)
        best_ls = torch.where(better[:, None, None], ls, best_ls)
        best_lv = torch.where(better[:, None, None], lv, best_lv)

    def z(l):  # decision logit: class-1 logit minus class-0 logit, in float32, then widened
        return (l[..., 1] - l[..., 0]).double().cpu().numpy()

    out = {"z_final_score": z(ls), "z_final_val": z(lv), "z_es_score": z(best_ls), "z_es_val": z(best_lv),
           "p_final": pc.double().cpu().numpy(), "p_es": best_p.double().cpu().numpy(),
           "es_epoch": best_epoch.cpu().numpy(), "val_loss_min": best_loss.double().cpu().numpy(),
           "val_loss_final": vloss.double().cpu().numpy()}
    for k, v in out.items():
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f"non-finite output in {k}")
    return out
