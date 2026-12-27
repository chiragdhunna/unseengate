"""Hide the outcomes of blocked customers in real data, then ask each gate."""

from __future__ import annotations

from collections import Counter
from importlib import resources

import numpy as np

from unseengate.gate import Log, decide, usual_gate

CASES = {
    "upgrade": "A better model, trained on everyone",
    "shortcut": "Retrained only on approved customers",
}


def load_credit() -> dict[str, np.ndarray]:
    path = resources.files("unseengate").joinpath("credit.csv")
    with path.open(encoding="utf-8") as f:
        names = f.readline().strip().split(",")
        table = np.loadtxt(f, delimiter=",", dtype=int)
    return {name: table[:, i].astype(bool) for i, name in enumerate(names)}


def hide(old, new, bad, rate: float, rng: np.random.Generator) -> Log:
    """What the log would look like if ``rate`` of the blocked customers were let through."""
    chance = np.where(old, 1.0, rate)
    seen = old | (rng.random(len(old)) < rate)
    return Log(old, new, chance, seen, bad & seen, np.ones(len(old)))


def run_bench(repeats: int = 400, rates=(0.0, 0.02, 0.05, 0.1, 0.2), margin: float = 0.2) -> dict:
    data = load_credit()
    n = len(data["bad"])
    out: dict = {"customers": n, "margin": margin, "loss": 1.0, "repeats": repeats, "cases": {}}
    for case, what in CASES.items():
        old, new = data[f"{case}_champion"], data[f"{case}_challenger"]
        value = np.where(data["bad"], -1.0, margin)
        truth = float(((new.astype(int) - old.astype(int)) * value).mean())
        entry: dict = {"what": what, "true_gain_per_1000": round(truth * 1000, 2), "rates": {}}
        for rate in rates:
            rng = np.random.default_rng(1)
            verdicts, usual, covered = Counter(), Counter(), 0
            for _ in range(repeats):
                pick = rng.integers(0, n, n)  # a fresh sample of customers each time
                log = hide(old[pick], new[pick], data["bad"][pick], rate, rng)
                v = decide(log, margin)
                verdicts[v.decision] += 1
                covered += v.low <= truth <= v.high
                usual["better" if usual_gate(log, margin) > 0 else "worse"] += 1
            entry["rates"][str(rate)] = {
                "unseengate": dict(verdicts),
                "usual_gate": dict(usual),
                "range_contains_truth": covered,
            }
        out["cases"][case] = entry
    return out
