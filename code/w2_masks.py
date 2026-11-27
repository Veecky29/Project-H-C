"""H-C week 2: is the harm of a degenerate channel in the INPUT or in the LOSS?

2x2 on one shared-trunk model (a shared trunk is required: with a closed-form solve
each output is fitted independently and loss-weighting effects cannot appear):

  A  input:all      loss:all      (baseline)
  B  input:no-rain  loss:all
  C  input:all      loss:no-rain
  D  input:no-rain  loss:no-rain

Scoring is always on the CLEAN target channels only, so the score never rewards or
punishes the degenerate channel itself.

Pre-registered reading (prereg/AMENDMENT_1.md):
  C ~ D << A ~ B  -> harm is on the LOSS side (H4 holds)
  B ~ D << A ~ C  -> harm is on the INPUT side (back to representation contamination)
  A ~ B ~ C ~ D   -> H4 fails, close the direction

CPU only: the GPU is busy with the FEDformer reproduction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "/root/autodl-tmp/sheaf_w12")
import data as D  # noqa: E402


class JointMLP(nn.Module):
    """Per-window RevIN, then one shared trunk over all channels -> all horizons."""

    def __init__(self, C, H, hidden=256, floor=0.1):
        super().__init__()
        self.C, self.H, self.floor = C, H, floor
        self.net = nn.Sequential(
            nn.Linear(C * H, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, C * H))

    def forward(self, x):                      # (B, L, C) with L == H here
        mu = x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True).clamp_min(self.floor)
        z = (x - mu) / sd
        B, L, C = z.shape
        out = self.net(z.permute(0, 2, 1).reshape(B, C * L))
        return out.reshape(B, C, self.H).permute(0, 2, 1), mu, sd   # (B,H,C)


def panel(DS, rain, cond, seed, epochs, batch, lr):
    """Return test MSE on clean channels for one condition."""
    torch.manual_seed(seed); np.random.seed(seed)
    win, _, C = D.build(DS, "/root/autodl-tmp/benchmark", 96, 96, stride_train=4,
                        channels=9999)
    (xtr, ytr), (xva, yva), (xte, yte) = win["train"], win["val"], win["test"]
    dev = "cpu"
    clean = [c for c in range(C) if c not in rain]
    drop_in = cond in ("B", "D")
    drop_loss = cond in ("C", "D")

    model = JointMLP(C, 96).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mk = lambda a, b, sh: DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(b)),
                                     batch_size=batch, shuffle=sh, num_workers=0)
    ltr, lva, lte = mk(xtr, ytr, True), mk(xva, yva, False), mk(xte, yte, False)

    def prep(x):
        x = x.clone()
        if drop_in:
            x[:, :, rain] = 0.0
        return x

    def masked_mse(pred, tgt_norm):
        if drop_loss:
            return ((pred[:, :, clean] - tgt_norm[:, :, clean]) ** 2).mean()
        return ((pred - tgt_norm) ** 2).mean()

    for ep in range(epochs):
        model.train()
        for xb, yb in ltr:
            opt.zero_grad()
            pred, mu, sd = model(prep(xb))
            loss = masked_mse(pred, (yb - mu) / sd)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # validate on clean channels only
        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in lva:
                pred, mu, sd = model(prep(xb))
                p = pred * sd + mu
                d = (p[:, :, clean] - yb[:, :, clean]) ** 2
                se += float(d.sum()); n += d.numel()
        v = se / n
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in lte:
            pred, mu, sd = model(prep(xb))
            p = pred * sd + mu
            d = (p[:, :, clean] - yb[:, :, clean]) ** 2
            se += float(d.sum()); n += d.numel()
    return se / n, epochs - 1, len(xtr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", default="2026,2027,2028")
    ap.add_argument("--out", default="/root/autodl-tmp/hc_w2.jsonl")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:
        a.epochs, seeds = 2, [2026]

    configs = {
        "Weather": dict(rain=[14, 15]),      # rain (mm), raining (s) -- 0-based, verified
        "ETTm1": dict(rain=[]),              # control: no known degenerate column
    }
    for ds, cfg in configs.items():
        for cond in ("A", "B", "C", "D"):
            for seed in seeds:
                t0 = time.time()
                mse, bep, ntr = panel(ds, cfg["rain"], cond, seed, a.epochs, a.batch, a.lr)
                rec = dict(dataset=ds, cond=cond, seed=seed, test_mse_clean=round(mse, 6),
                           best_epoch=bep, n_train=ntr, seconds=round(time.time() - t0, 1))
                print(json.dumps(rec), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()


