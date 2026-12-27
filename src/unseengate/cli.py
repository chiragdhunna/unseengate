from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from unseengate import __version__
from unseengate.bench import run_bench
from unseengate.gate import Log, decide, plan, usual_gate

EXIT = {"better": 0, "worse": 1, "can't tell": 3}
YES, NO = {"1", "true", "yes"}, {"0", "false", "no"}


def read_log(path: str) -> Log:
    """Columns: old, new, outcome, and optionally chance and amount."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, names = list(reader), set(reader.fieldnames or [])
    if missing := {"old", "new", "outcome"} - names:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")

    def flag(row: dict, line: int, name: str) -> bool:
        text = (row[name] or "").strip().lower()
        if text not in YES | NO:
            raise ValueError(f"line {line}: {name} must be 1 or 0, found {row[name]!r}")
        return text in YES

    def number(row: dict, line: int, name: str, default: float) -> float:
        try:
            return float(row[name]) if name in names else default
        except ValueError:
            raise ValueError(f"line {line}: {name} is not a number: {row[name]!r}") from None

    old, new, chance, seen, bad, amount = [], [], [], [], [], []
    for line, row in enumerate(rows, 2):
        old.append(flag(row, line, "old"))
        new.append(flag(row, line, "new"))
        known = bool((row["outcome"] or "").strip())
        seen.append(known)
        bad.append(flag(row, line, "outcome") if known else False)
        chance.append(number(row, line, "chance", 1.0 if old[-1] else 0.0))
        amount.append(number(row, line, "amount", 1.0))
        if old[-1] and not known:
            raise ValueError(f"line {line}: approved cases need an outcome; leave out pending ones")
    return Log(
        np.array(old, bool),
        np.array(new, bool),
        np.array(chance, float),
        np.array(seen, bool),
        np.array(bad, bool),
        np.array(amount, float),
    )


def _check(args) -> int:
    log = read_log(args.log)
    v = decide(log, args.margin, args.loss, args.confidence, args.blocked_riskier)
    usual = usual_gate(log, args.margin, args.loss)
    print(f"The new policy is: {v.decision.upper()}")
    print(f"  {v.reason}")
    print(f"  gain per 1,000 cases: between {v.low * 1000:+.1f} and {v.high * 1000:+.1f}")
    print(f"  newly blocked {v.newly_blocked:.1%}, newly approved {v.newly_approved:.1%}")
    print(f"  known outcomes among the newly approved: {v.outcomes}")
    print(f"  the usual check, on approved cases only, would say {usual * 1000:+.1f}")
    if v.decision == "can't tell" and v.newly_approved:
        print("Run 'unseengate plan' to see how much exploration would settle it.")
    return EXIT[v.decision]


def _plan(args) -> int:
    log = read_log(args.log)
    print("explore   useful outcomes   cost per 10,000   gain known to within")
    for e in plan(log, margin=args.margin, loss=args.loss, bad_rate=args.bad_rate):
        print(
            f"{e.rate:6.0%} {e.outcomes:17,} {e.cost:17,.1f} {e.half_width * 1000:12.1f} per 1,000"
        )
    print(f"Costs assume that {args.bad_rate:.0%} of blocked cases are bad (--bad-rate).")
    return 0


def _bench(args) -> int:
    result = run_bench(50 if args.quick else args.repeats)
    for case in result["cases"].values():
        print(f"\n{case['what']}: true gain {case['true_gain_per_1000']:+.1f} per 1,000")
        for rate, r in case["rates"].items():
            show = [
                ", ".join(f"{k} {n}" for k, n in r[g].items()) for g in ("unseengate", "usual_gate")
            ]
            print(f"  explore {float(rate):4.0%}   unseengate: {show[0]:<34} usual gate: {show[1]}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="unseengate", description="A promotion gate for models whose blocked cases go unseen"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("check", help="compare two policies; exit 0 better, 1 worse, 3 can't tell")
    p.add_argument("log")
    p.add_argument("--margin", type=float, default=0.2, help="earned on a good case, per amount")
    p.add_argument("--loss", type=float, default=1.0, help="lost on a bad case, per amount")
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--blocked-riskier", action="store_true")
    p.set_defaults(run=_check)
    p = sub.add_parser("plan", help="show what exploration would cost and teach")
    p.add_argument("log")
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--loss", type=float, default=1.0)
    p.add_argument("--bad-rate", type=float, default=0.35)
    p.set_defaults(run=_plan)
    p = sub.add_parser("bench", help="replay real credit data with hidden outcomes")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--repeats", type=int, default=400)
    p.add_argument("--out")
    p.set_defaults(run=_bench)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError) as error:
        print(f"unseengate: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
