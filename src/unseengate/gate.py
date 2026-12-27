"""Compare two approve/block policies when blocked cases have no outcome.

Only cases where the two policies disagree matter:

* newly blocked: the old policy approved them, so their outcomes are known;
* newly approved: the old policy blocked them, so outcomes exist only for the few that
  were let through on purpose, with a recorded probability.

Newly approved cases that had no chance of being let through can have any outcome. They
widen the answer from a number to a range, and the verdict must hold across all of it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MIN_OUTCOMES = 20


@dataclass(frozen=True)
class Log:
    """One row per case, all decided by the old policy plus random exploration."""

    old: np.ndarray  # would the old policy approve?
    new: np.ndarray  # would the new policy approve?
    chance: np.ndarray  # probability that this case was approved in reality
    seen: np.ndarray  # was it approved, so that the outcome is known?
    bad: np.ndarray  # the outcome; ignored where not seen
    amount: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.old)
        for name in ("new", "chance", "seen", "bad", "amount"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"column {name} has a different length")
        if n == 0:
            raise ValueError("the log is empty")
        if ((self.chance < 0) | (self.chance > 1)).any():
            raise ValueError("chance must be between 0 and 1")
        if (self.seen & (self.chance == 0)).any():
            raise ValueError("a case was approved although its recorded chance is 0")
        if (self.old & (self.chance < 1)).any():
            raise ValueError("cases the old policy approves must have chance 1")
        if (~np.isfinite(self.amount) | (self.amount < 0)).any():
            raise ValueError("amounts must be zero or more")


@dataclass(frozen=True)
class Verdict:
    decision: str  # "better", "worse" or "can't tell"
    low: float  # gain per case, lower end including sampling error
    high: float
    best_guess: tuple[float, float]  # the range before sampling error
    newly_approved: float
    newly_blocked: float
    outcomes: int  # known outcomes among the newly approved
    blind: float  # share of all cases that is newly approved without any chance of an outcome
    reason: str


def _mean(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted mean and its variance."""
    total = weights.sum()
    mean = float((weights * values).sum() / total)
    spread = float(((weights * (values - mean)) ** 2).sum() / total**2)
    n = len(values)
    return mean, spread * n / max(n - 1, 1)


def _student(p: float, df: int) -> float:
    """Student t quantile (Cornish-Fisher expansion, accurate for df >= 10)."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(p)
    a = (z**3 + z) / 4
    b = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    return z + a / df + b / df**2


def decide(
    log: Log,
    margin: float = 0.2,
    loss: float = 1.0,
    confidence: float = 0.95,
    blocked_riskier: bool = False,
) -> Verdict:
    """``margin`` is earned per unit of amount on a good case, ``loss`` is lost on a bad one.

    ``blocked_riskier`` adds the assumption that unseen blocked cases are, on average, at
    least as bad as the cases the old policy approved. It can only lower the upper end.
    """
    if margin <= 0 or loss <= 0 or not 0 < confidence < 1:
        raise ValueError("margin and loss must be positive, and confidence between 0 and 1")
    n = len(log.old)
    value = np.where(log.bad, -loss, margin) * log.amount
    came_in, went_out = log.new & ~log.old, log.old & ~log.new
    reachable = came_in & (log.chance > 0)
    blind = came_in & (log.chance == 0)
    known = reachable & log.seen

    # Per-case contributions that are fully known: the newly blocked.
    known_part = np.where(went_out, -value, 0.0)
    low_part, high_part = known_part.copy(), known_part.copy()
    low_part[blind] = -loss * log.amount[blind]
    high_part[blind] = margin * log.amount[blind]
    if blocked_riskier and blind.any():
        good = float(value[log.old].sum() / max(log.amount[log.old].sum(), 1e-12))
        high_part[blind] = min(margin, good) * log.amount[blind]

    outcomes = int(known.sum())
    extra, freedom = 0.0, n - 1
    if reachable.any() and outcomes >= MIN_OUTCOMES:
        mean, variance = _mean(value[known], 1 / log.chance[known])
        low_part[reachable] = high_part[reachable] = mean
        extra, freedom = variance * reachable.mean() ** 2, outcomes - 1
    elif reachable.any():  # too few outcomes to trust an average, so assume nothing
        low_part[reachable] = -loss * log.amount[reachable]
        high_part[reachable] = margin * log.amount[reachable]

    t = _student(0.5 + confidence / 2, min(freedom, 10**6))
    guess = float(low_part.mean()), float(high_part.mean())
    low = guess[0] - t * math.sqrt(low_part.var(ddof=1) / n + extra)
    high = guess[1] + t * math.sqrt(high_part.var(ddof=1) / n + extra)
    if low > 0:
        decision, reason = "better", "the gain is positive across the whole range"
    elif high < 0:
        decision, reason = "worse", "the gain is negative across the whole range"
    elif not came_in.any() and not went_out.any():
        decision, reason = "can't tell", "both policies make the same decisions"
    elif outcomes < MIN_OUTCOMES and came_in.any():
        decision = "can't tell"
        reason = f"only {outcomes} outcomes for cases that would be newly approved"
    elif blind.any() and guess[0] < 0 < guess[1]:
        decision, reason = "can't tell", "some newly approved cases had no chance of an outcome"
    else:
        decision, reason = "can't tell", "the difference is too small for this much data"
    return Verdict(
        decision,
        low,
        high,
        guess,
        float(came_in.mean()),
        float(went_out.mean()),
        outcomes,
        float(blind.mean()),
        reason,
    )


def usual_gate(log: Log, margin: float = 0.2, loss: float = 1.0) -> float:
    """What most teams compute: the gain on cases that have an outcome."""
    cases = log.old
    value = np.where(log.bad, -loss, margin) * log.amount
    return float(-value[cases & ~log.new].sum() / len(log.old))


@dataclass(frozen=True)
class Exploration:
    rate: float
    outcomes: int  # expected useful outcomes per 10,000 cases
    cost: float  # expected cost per 10,000 cases, in units of amount
    half_width: float  # expected uncertainty of the gain, per case


def plan(
    log: Log,
    rates: Sequence[float] = (0.01, 0.02, 0.05, 0.1, 0.2),
    margin: float = 0.2,
    loss: float = 1.0,
    bad_rate: float = 0.35,
    confidence: float = 0.95,
) -> list[Exploration]:
    """What letting a random share of blocked cases through would cost and teach.

    ``bad_rate`` is your guess for blocked cases. It affects the plan, never a verdict.
    """
    if not 0 <= bad_rate <= 1 or any(not 0 < r <= 1 for r in rates):
        raise ValueError("bad_rate and rates must be between 0 and 1")
    n = len(log.old)
    came_in, blocked = log.new & ~log.old, ~log.old
    went_out = np.where(log.old & ~log.new, np.where(log.bad, loss, -margin) * log.amount, 0.0)
    typical = float(log.amount[came_in].mean()) if came_in.any() else 0.0
    each = (bad_rate * loss - (1 - bad_rate) * margin) * float(
        log.amount[blocked].mean() if blocked.any() else 0
    )
    spread = (loss + margin) ** 2 * bad_rate * (1 - bad_rate) * typical**2
    out = []
    for rate in rates:
        useful = came_in.sum() * rate
        noise = went_out.var() / n + came_in.mean() ** 2 * spread / max(useful, 1e-9)
        out.append(
            Exploration(
                rate,
                round(useful / n * 10_000),
                float(blocked.mean() * rate * each * 10_000),
                _student(0.5 + confidence / 2, max(int(useful) - 1, 10)) * math.sqrt(noise),
            )
        )
    return out
