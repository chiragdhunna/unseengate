import csv

import numpy as np
import pytest

from unseengate.bench import hide, load_credit, run_bench
from unseengate.cli import main
from unseengate.explore import Explorer
from unseengate.gate import Log, _student, decide, plan, usual_gate


def world(n=20_000, in_bad=0.1, out_bad=0.5, rate=0.2, seed=0):
    """20% newly approved, 20% newly blocked, with chosen risks."""
    rng = np.random.default_rng(seed)
    kind = rng.random(n)
    old, new = kind > 0.4, (kind > 0.6) | (kind < 0.2)
    risk = np.where(kind < 0.2, in_bad, np.where((kind > 0.4) & (kind <= 0.6), out_bad, 0.2))
    return hide(old, new, rng.random(n) < risk, rate, rng)


def test_clear_cases():
    assert decide(world(in_bad=0.05, out_bad=0.6)).decision == "better"
    assert decide(world(in_bad=0.9, out_bad=0.05)).decision == "worse"


def test_without_exploration_the_range_covers_every_possibility():
    log = world(rate=0.0)
    v = decide(log)
    assert v.decision == "can't tell"
    assert v.outcomes == 0
    came_in = (log.new & ~log.old).mean()
    assert v.best_guess[1] - v.best_guess[0] == pytest.approx(came_in * 1.2)


def test_hidden_outcomes_cannot_influence_the_verdict():
    log = world(rate=0.05)
    flipped = Log(log.old, log.new, log.chance, log.seen, log.bad ^ ~log.seen, log.amount)
    assert decide(log) == decide(flipped)


def test_a_policy_that_only_blocks_more_needs_no_exploration():
    rng = np.random.default_rng(0)
    old, bad = np.ones(5000, bool), rng.random(5000) < 0.3
    risky = bad & (rng.random(5000) < 0.8)
    log = Log(old, ~risky, np.ones(5000), old, bad, np.ones(5000))
    assert decide(log).decision == "better"


def test_identical_policies():
    log = world()
    v = decide(Log(log.old, log.old, log.chance, log.seen, log.bad, log.amount))
    assert (v.decision, v.reason) == ("can't tell", "both policies make the same decisions")


def test_uneven_exploration_is_corrected():
    # Risky cases are let through four times as often. A plain average would be fooled.
    rng = np.random.default_rng(3)
    n = 200_000
    risky = rng.random(n) < 0.5
    bad = rng.random(n) < np.where(risky, 0.6, 0.1)
    chance = np.where(risky, 0.4, 0.1)
    seen = rng.random(n) < chance
    log = Log(np.zeros(n, bool), np.ones(n, bool), chance, seen, bad & seen, np.ones(n))
    truth = np.where(bad, -1.0, 0.2).mean()
    v = decide(log)
    assert v.low < truth < v.high
    assert v.best_guess[0] == pytest.approx(truth, abs=0.01)


def test_intervals_cover_the_truth():
    truth = 0.2 * (0.8 * 0.2 - 0.2) - 0.2 * (0.7 * 0.2 - 0.3)
    hits = 0
    for seed in range(300):
        v = decide(world(6000, 0.2, 0.3, 0.05, seed))
        hits += v.low <= truth <= v.high
    assert hits >= 275  # 95% of 300 is 285


def test_the_risk_assumption_only_lowers_the_upper_end():
    log = world(rate=0.0)
    plain, assumed = decide(log), decide(log, blocked_riskier=True)
    assert assumed.low == pytest.approx(plain.low)
    assert assumed.high < plain.high


def test_student_quantiles_match_tables():
    assert _student(0.975, 19) == pytest.approx(2.093, abs=2e-3)
    assert _student(0.975, 10**6) == pytest.approx(1.960, abs=1e-3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"chance": [0.0, 1.0]}, "recorded chance is 0"),
        ({"chance": [1.0, 2.0]}, "between 0 and 1"),
        ({"amount": [1.0, -1.0]}, "zero or more"),
        ({"old": [True, True], "chance": [0.5, 1.0]}, "must have chance 1"),
        ({"bad": [True]}, "different length"),
    ],
)
def test_impossible_logs_are_rejected(change, message):
    base = {
        "old": [False, True],
        "new": [True, True],
        "chance": [0.5, 1.0],
        "seen": [True, True],
        "bad": [False, False],
        "amount": [1.0, 1.0],
    }
    with pytest.raises(ValueError, match=message):
        Log(**{k: np.array(v) for k, v in (base | change).items()})


def test_explorer_is_random_repeatable_and_capped():
    e = Explorer(0.1)
    picks = [e(f"c{i}", False) for i in range(20_000)]
    assert 0.09 < np.mean([p[0] for p in picks]) < 0.11
    assert {p[1] for p in picks} == {0.1}
    assert Explorer(0.1)("c1", False) == picks[1]
    assert e("x", True) == (True, 1.0)
    capped = Explorer(1.0, budget=5)
    assert [capped(str(i), False, 2.0) for i in range(3)] == [
        (True, 1.0),
        (True, 1.0),
        (False, 0.0),
    ]
    assert Explorer(1.0, max_amount=10)("big", False, 11) == (False, 0.0)


def test_plan_gets_more_precise_and_more_expensive():
    steps = plan(world(rate=0.0))
    assert [s.half_width for s in steps] == sorted((s.half_width for s in steps), reverse=True)
    assert [s.cost for s in steps] == sorted(s.cost for s in steps)


def test_real_data_the_usual_gate_promotes_a_harmful_model():
    d = load_credit()
    old, new = d["shortcut_champion"], d["shortcut_challenger"]
    truth = ((new.astype(int) - old.astype(int)) * np.where(d["bad"], -1, 0.2)).mean()
    log = hide(old, new, d["bad"], 0.1, np.random.default_rng(0))
    assert truth < 0 < usual_gate(log)
    assert decide(log).decision != "better"


def test_benchmark_never_gives_the_opposite_answer_often():
    result = run_bench(40, rates=(0.05,))
    assert result["cases"]["shortcut"]["rates"]["0.05"]["unseengate"].get("better", 0) <= 2
    assert result["cases"]["upgrade"]["rates"]["0.05"]["unseengate"].get("worse", 0) <= 2


def write(path, log):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["old", "new", "chance", "outcome", "amount"])
        for o, n, c, s, b, a in zip(
            log.old, log.new, log.chance, log.seen, log.bad, log.amount, strict=True
        ):
            w.writerow([int(o), int(n), c, int(b) if s else "", a])


@pytest.mark.parametrize(
    ("settings", "code"),
    [
        ({"in_bad": 0.05, "out_bad": 0.6}, 0),
        ({"in_bad": 0.9, "out_bad": 0.05}, 1),
        ({"rate": 0.0}, 3),
    ],
)
def test_check_command(tmp_path, capsys, settings, code):
    write(tmp_path / "log.csv", world(4000, **settings))
    assert main(["check", str(tmp_path / "log.csv")]) == code
    assert "The new policy is" in capsys.readouterr().out
    assert main(["plan", str(tmp_path / "log.csv")]) == 0


def test_bad_files_are_clean_errors(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    for text, message in (
        ("old,new\n1,1\n", "missing columns: outcome"),
        ("old,new,outcome\n1,maybe,0\n", "line 2: new"),
        ("old,new,outcome\n1,1,\n", "need an outcome"),
    ):
        bad.write_text(text)
        assert main(["check", str(bad)]) == 2
        assert message in capsys.readouterr().err
