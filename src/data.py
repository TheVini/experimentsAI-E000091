"""E000091: the nine closed-form tasks of E000027-r2, with an EXTRAPOLATION split. Raw inputs live in R = (0.5, 2.0); the network sees them scaled to [-1, 1] by the FULL range.
Train and validation inputs are drawn uniformly in the lower 70% of each input range (scaled values in [-1, 0.4]); the interpolation test set is a fresh draw from the same region;
the extrapolation test set draws EVERY input in the upper 30% of its range (scaled values in [0.4, 1]), a region never seen in training. Targets are standardized with TRAIN statistics."""
import math

import torch

SIZES = {"train": 5000, "val": 1000, "test": 5000, "extrap": 5000}
SPLIT = 0.7                   # fraction of each input range used for training
R = (0.5, 2.0)

# name: (structure, input ranges, formula)
TASKS_DEF = {
    # additive: a sum of univariate functions of different shapes
    "add1": ("additive", [R, R, R], lambda a, b, c: torch.sin(3 * a) + b ** 2 + torch.exp(c)),
    "add2": ("additive", [R, R, R], lambda a, b, c: torch.tanh(3 * (a - 1.2)) + torch.log(b) + c ** 3),
    "add3": ("additive", [R, R, R, R], lambda a, b, c, d: torch.sin(4 * a) + torch.cos(3 * b) + c ** 2 + torch.sqrt(d)),
    # multiplicative: a product of powers of the inputs
    "mul1": ("multiplicative", [R, R, R], lambda a, b, c: a * b / c ** 2),
    "mul2": ("multiplicative", [R, R, R], lambda a, b, c: a ** 1.5 * b ** -0.5 * c),
    "mul3": ("multiplicative", [R, R, R, R], lambda a, b, c, d: a * b * c / d),
    # mixed: neither purely additive nor purely a product
    "mix1": ("mixed", [R, R, R], lambda a, b, c: (a + b) * c),
    "mix2": ("mixed", [R, R, R, R], lambda a, b, c, d: a * b + c * d),
    "mix3": ("mixed", [R, R, R, R], lambda a, b, c, d: (a + b) / (c + d)),
}
TASKS = list(TASKS_DEF)
STRUCTURE = {k: v[0] for k, v in TASKS_DEF.items()}


def load(task, dev="cuda", data_seed=777):
    _, ranges, f = TASKS_DEF[task]
    g = torch.Generator().manual_seed(data_seed)
    n_in = sum(SIZES[k] for k in ("train", "val", "test"))
    u_in = torch.rand(n_in, len(ranges), generator=g) * SPLIT                     # lower 70% of every range
    u_ex = SPLIT + torch.rand(SIZES["extrap"], len(ranges), generator=g) * (1 - SPLIT)    # upper 30% of every range
    u = torch.cat([u_in, u_ex])
    raw = [lo + (hi - lo) * u[:, j] for j, (lo, hi) in enumerate(ranges)]
    x, y = u * 2 - 1, f(*raw)
    p = torch.randperm(n_in, generator=g)
    i = {"train": p[:SIZES["train"]], "val": p[SIZES["train"]:SIZES["train"] + SIZES["val"]], "test": p[SIZES["train"] + SIZES["val"]:], "extrap": torch.arange(n_in, n_in + SIZES["extrap"])}
    dd = {k: (x[v], y[v]) for k, v in i.items()}
    mu, sd = dd["train"][1].mean(), dd["train"][1].std()
    return {k: (a.to(dev), ((b - mu) / sd).to(dev)) for k, (a, b) in dd.items()}
