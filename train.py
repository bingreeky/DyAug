import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from data import DATA, SNAP, Queries, Sequence, load
from model import DynamicLinkPredictor


@dataclass(frozen=True)
class Config:
    backbone: str
    augmented: bool
    activity: bool
    magnitude: bool
    steps: int
    patience: int
    dim: int = 32
    heads: int = 2
    window: int = 4
    drop: float = 0.1
    temporal_drop: float | None = None
    lr: float = 0.01
    cosine: bool = True
    scale: float = 5.0
    every: int = 5
    mix: float = 0.25
    cr: float = 0.02
    cl: float = 0.03
    prior: float = 0.0
    shortcut: float = 0.0
    cost: float = 0.06
    entropy: float = 0.02
    stop_env: bool = True
    residual_gate: float | None = 0.35


SETTINGS = {
    "dysat": {
        "collab": (
            dict(heads=1, drop=0.2, lr=0.012),
            dict(steps=210, patience=40, window=6, scale=8.0),
            dict(
                steps=255,
                patience=55,
                scale=7.0,
                mix=0.33,
                cl=0.01,
                prior=-1.0,
                shortcut=0.4,
                cost=0.0,
                entropy=0.005,
                stop_env=False,
                residual_gate=None,
            ),
        ),
        "yelp": (
            dict(drop=0.12, lr=0.008, scale=7.0),
            dict(steps=240, patience=45),
            dict(
                steps=250,
                patience=50,
                mix=0.15,
                cr=0.01,
                cl=0.025,
                prior=-0.5,
                cost=0.05,
                entropy=0.005,
                residual_gate=0.5,
            ),
        ),
        "act": (
            {},
            dict(steps=100, patience=20, dim=128, heads=16, temporal_drop=0.5, every=4),
            dict(
                steps=250,
                patience=50,
                dim=16,
                window=12,
                drop=0.25,
                lr=0.015,
                scale=2.0,
                mix=0.4,
                cr=0.01,
                cl=0.025,
                prior=-0.5,
                cost=0.12,
                entropy=0.04,
            ),
        ),
        "bitcoin": (
            dict(window=8),
            dict(steps=170, patience=30, drop=0.12, lr=0.009, cosine=False, scale=4.0),
            dict(
                steps=180,
                patience=35,
                dim=16,
                drop=0.25,
                lr=0.012,
                scale=2.5,
                mix=0.4,
                cost=0.08,
                entropy=0.035,
                residual_gate=0.2,
            ),
        ),
        "uci": (
            dict(steps=180, patience=35, dim=16, window=7),
            dict(drop=0.2, cosine=False, scale=4.0),
            dict(
                drop=0.25, lr=0.012, scale=2.5, mix=0.4, cost=0.08, entropy=0.035, residual_gate=0.2
            ),
        ),
    },
    "gcn_gru": {
        "collab": (dict(steps=190, patience=35, dim=48, window=3, lr=0.008, scale=7.0), {}, {}),
        "yelp": (dict(steps=190, patience=35, dim=48, window=3, lr=0.008, scale=7.0), {}, {}),
        "act": (
            dict(steps=190, patience=35),
            dict(window=6, drop=0.15, lr=0.012),
            dict(dim=16, window=10, drop=0.25, lr=0.015, scale=2.0),
        ),
        "bitcoin": (
            dict(steps=180, patience=35, dim=16, window=8),
            dict(drop=0.2, cosine=False, scale=4.0),
            dict(
                drop=0.25, lr=0.012, scale=2.5, mix=0.4, cost=0.08, entropy=0.035, residual_gate=0.2
            ),
        ),
        "uci": (
            dict(steps=180, patience=35, dim=16, window=7),
            dict(drop=0.2, cosine=False, scale=4.0),
            dict(
                drop=0.25, lr=0.012, scale=2.5, mix=0.4, cost=0.08, entropy=0.035, residual_gate=0.2
            ),
        ),
    },
}


def config(name, backbone, augmented):
    common, vanilla, full = SETTINGS[backbone][name]
    return Config(
        backbone,
        augmented,
        name in SNAP,
        name == "collab",
        **common,
        **(full if augmented else vanilla),
    )


def split(x, d, start, end, window):
    lo = max(start - max(window, 3), 0)
    block = {k: v[lo:end] for k, v in d.items()}
    g = Sequence(x, block, end - lo)
    return g, Queries(g, block, start - lo, end - lo, window)


def heldout(x, d, start, end, window):
    g = Sequence(x, d, end)
    return g, Queries(g, d, start, end, window)


@torch.inference_mode()
def evaluate(model, g, q, metrics=(roc_auc_score,)):
    model.eval()
    s = model(g, q).numpy()
    y = q.label.numpy()
    return [np.mean([metric(y[a:b], s[a:b]) for _, a, b in q.bounds]) for metric in metrics]


def train(name, x, d, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a, b, c = DATA[name][:3]
    batches = [
        split(x, d, int(ts[0]), int(ts[-1]) + 1, cfg.window)
        for ts in np.array_split(np.arange(1, a), a // 2)
    ]
    val = heldout(x, d, a, a + b, cfg.window)
    model = DynamicLinkPredictor(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.001)
    best = -1
    for step in range(1, cfg.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        i = (step - 1) % len(batches)
        if i == 0:
            order = rng.permutation(len(batches))
        loss = model(*batches[order[i]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % cfg.every == 0 or step == cfg.steps:
            auc = evaluate(model, *val)[0]
            if auc > best:
                best, at = auc, step
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if step - at >= cfg.patience:
                break
    model.load_state_dict(state)
    test = heldout(x, d, a + b, a + b + c, cfg.window)
    auc, ap = evaluate(model, *test, (roc_auc_score, average_precision_score))
    method = "full" if cfg.augmented else "vanilla"
    Path("weights").mkdir(exist_ok=True)
    torch.save(state, f"weights/{name}_{cfg.backbone}_{method}_{seed}.pt")
    print(f"{name} {cfg.backbone} {method} seed={seed}  AUC {auc:.6f}  AP {ap:.6f}", flush=True)
    return auc, ap


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATA, default="collab", type=str.lower)
    p.add_argument("--backbone", choices=SETTINGS, default="dysat")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--dyaug-only", action="store_true", help="Train only the full DyAug model")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    x, d = load(args.dataset)
    results = {"full": []} if args.dyaug_only else {"vanilla": [], "full": []}
    for seed in args.seeds:
        for method, scores in results.items():
            cfg = config(args.dataset, args.backbone, method == "full")
            scores.append(train(args.dataset, x, d, cfg, seed))
    for method, scores in results.items():
        if len(scores) > 1:
            values = np.asarray(scores) * 100
            auc, ap = values.mean(axis=0)
            auc_sd, ap_sd = values.std(axis=0, ddof=1)
            print(
                f"{args.dataset} {args.backbone} {method} n={len(scores)}  "
                f"AUC (%) {auc:.2f} ± {auc_sd:.2f}  AP (%) {ap:.2f} ± {ap_sd:.2f}"
            )
