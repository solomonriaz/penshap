"""Train PenSHAP or a matched pooling baseline from the same drawings."""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import LABELS
from .features import HORIZONTAL, WIDTH, load
from .model import StrokeNet


def batches(counts, batch_size, rng=None):
    """Group similar stroke counts to minimize padding. All examples are used."""
    chunks = []
    boundaries = [0, 3, 6, 10, 16, 32, 64, 128, 256, 512, max(513, int(counts.max()))]
    for lo, hi in pairwise(boundaries):
        positions = np.flatnonzero((counts > lo) & (counts <= hi))
        if rng is not None:
            rng.shuffle(positions)
        for start in range(0, len(positions), batch_size):
            chunks.append((positions[start : start + batch_size], hi))
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


class Epoch:
    def __init__(self, split, device, data=None):
        if data is None:
            data = load(split)
        self.x = torch.from_numpy(data.x).to(device)
        self.labels = data.labels
        self.offsets = data.offsets
        self.counts = data.counts
        print(split, len(self.counts), "drawings", len(self.x), "paths", flush=True)

    def get(self, ids, width):
        index = np.arange(width)[None, :]
        valid = index < self.counts[ids, None]
        rows = self.offsets[ids, None] + np.where(valid, index, 0)
        device = self.x.device
        x = self.x[torch.as_tensor(rows, device=device)]
        return (
            x,
            torch.as_tensor(valid, device=device),
            torch.as_tensor(self.labels[ids], device=device),
        )


@torch.no_grad()
def validate(model, ds):
    model.eval()
    logits = np.empty((len(ds.counts), len(LABELS)), dtype=np.float32)
    for ids, width in batches(ds.counts, 1024):
        x, mask, _ = ds.get(ids, width)
        logits[ids] = model(x, mask).cpu().numpy()
    nll = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(ds.labels)).item()
    acc = np.mean(logits.argmax(1) == ds.labels)
    return float(acc), nll


def fit(args, training_data=None, initial=None, save_last=False):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    train = Epoch("train", device, training_data)
    val = Epoch("val", device)
    model = StrokeNet(args.hidden, args.head).to(device)
    if initial is not None:
        model.load_state_dict(initial)
    print(args, sum(p.numel() for p in model.parameters()), "parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    best = float("inf")
    steps = len(batches(train.counts, args.batch)) * args.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=steps,
        pct_start=0.10,
        div_factor=8,
        final_div_factor=15,
    )
    reflect = torch.ones(WIDTH)
    reflect[HORIZONTAL] = -1
    reflect = reflect.to(device)
    stats = []
    args.output.mkdir(exist_ok=True, parents=True)
    for epoch in range(args.epochs):
        model.train()
        start = time.monotonic()
        running = torch.zeros((), device=device)
        for j, (ids, width) in enumerate(batches(train.counts, args.batch, rng)):
            x, mask, y = train.get(ids, width)
            flip = torch.rand(len(ids), 1, 1, device=device) < 0.5
            x = x * torch.where(flip, reflect, 1.0)
            x = x + 0.012 * torch.randn_like(x)
            logits = model(x, mask)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
            schedule.step()
            running += loss.detach() * len(ids)
            if epoch == 0 and j in (0, 20, 100):
                print(
                    "batch",
                    j,
                    round(float(running.item()), 2),
                    "seconds",
                    round(time.monotonic() - start, 1),
                )
        acc, nll = validate(model, val)
        stats.append(
            {
                "epoch": epoch + 1,
                "train_nll": float(running.item()) / len(train.counts),
                "val_acc": acc,
                "val_nll": nll,
            }
        )
        print(
            f"{epoch + 1:02d} acc {acc:.4f} nll {nll:.4f} train {stats[-1]['train_nll']:.4f} in {time.monotonic() - start:.2f}s",
            flush=True,
        )
        if (save_last and epoch + 1 == args.epochs) or (not save_last and nll < best):
            best = nll
            torch.save(
                {
                    "head": args.head,
                    "hidden": args.hidden,
                    "epoch": epoch + 1,
                    "state": model.state_dict(),
                },
                args.output / f"{args.head}.pt",
            )
        (args.output / f"{args.head}.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head", choices=["analytic", "linear", "nonlinear"], default="analytic"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--output", type=Path, default=Path("build/models"))
    fit(parser.parse_args())
