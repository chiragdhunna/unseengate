<p align="center">
  <img src="docs/cover.svg" width="100%" alt="unseengate: You blocked them, so you never learned if you were right. Now pick a new model.">
</p>

<p align="center">
  <a href="https://github.com/chiragdhunna/unseengate/actions/workflows/ci.yml"><img src="https://github.com/chiragdhunna/unseengate/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/cost-free%2C%20runs%20locally-2e7d32" alt="Free, runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-444" alt="MIT license"></a>
</p>

<p align="center"><a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#use-your-own-data">Your data</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#limits">Limits</a></p>

A fraud or credit model blocks a customer, and nobody ever finds out whether that was right. When a new model arrives, it is judged on the approved customers only, because they are the ones with outcomes. It is never asked about the customers it would newly let in.

**unseengate says "better", "worse" or "can't tell",** and it counts what you have not seen.

## Results

Real data: 14,000 customers from the public [credit card default dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). It holds every outcome, so we can hide those of "blocked" customers and still know the truth.

The new model below was retrained on approved customers only, a common shortcut:

| | Current model | New model |
| --- | --- | --- |
| AUC on approved customers, what you can see | 0.632 | **0.663** |
| AUC on everyone, the truth | **0.757** | 0.740 |

It looks better and is worse. It loses 9.6 units per 1,000 customers, where a good customer earns 0.2 and a bad one costs 1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="100%" alt="Out of 400 runs, the usual gate promoted the harmful model 400 times. unseengate promoted it once with 2 percent exploration and never with 5, 10 or 20 percent.">
</picture>

"Explore 5%" means that a random 5% of blocked customers were let through to learn from them. The price of caution is patience. How often unseengate reached the right verdict:

| Explore | Harmful model called "worse" | Real improvement called "better" |
| --- | --- | --- |
| 0% | 0 of 400 | 0 of 400 |
| 2% | 41 of 400 | 66 of 400 |
| 5% | 112 of 400 | 244 of 400 |
| 10% | 213 of 400 | 336 of 400 |
| 20% | 309 of 400 | 390 of 400 |

In all other runs but one it said "can't tell". Without any exploration that is the only honest answer. Full data: [`results/bench.json`](results/bench.json).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Everything runs on your computer, with no account and no download beyond the code.

```sh
git clone https://github.com/chiragdhunna/unseengate.git
cd unseengate
uv sync
uv run unseengate bench --quick
```

## Use your own data

Make a CSV with one row per case:

| Column | Meaning |
| --- | --- |
| `old` | 1 if the current model approves |
| `new` | 1 if the new model approves |
| `outcome` | 1 if it went bad, 0 if fine, empty if never seen |
| `chance` | Probability that this case was let through (optional) |
| `amount` | Size of the case (optional) |

```sh
uv run unseengate check decisions.csv --margin 0.02 --loss 1
uv run unseengate plan decisions.csv --margin 0.02 --loss 1
```

`check` exits with 0 for better, 1 for worse and 3 for can't tell, so a deployment pipeline can act on it. `plan` shows what each level of exploration would cost and how precise the answer would be.

To explore safely, ask the helper for each decision and log the chance it returns:

```python
from unseengate.explore import Explorer

explore = Explorer(rate=0.05, budget=10_000, max_amount=200)
approved, chance = explore(case_id, model_approves, amount)
```

## How it works

```mermaid
flowchart TD
    A[Cases where the two models disagree] --> B[Newly blocked]
    A --> C[Newly approved]
    B --> D[Outcomes are known]
    C --> E{Had a chance of<br>being let through?}
    E -->|yes| F[Estimate from those<br>who were]
    E -->|no| G[Assume the worst,<br>then the best]
    D --> H[A range for the gain]
    F --> H
    G --> H
    H --> I{Is the whole range<br>on one side of zero?}
    I -->|yes| J[Better or worse]
    I -->|no| K[Can't tell]
```

- **Unseen is not safe.** A case that could never have been let through gets the full range of outcomes, which is known as partial identification.
- **Uneven exploration is corrected** by the recorded chance, so you may explore small amounts more often than large ones.
- **Fewer than 20 useful outcomes count as none.**
- `--blocked-riskier` adds the assumption that unseen blocked cases are at least as bad as approved ones. It can only make a verdict of "worse" easier.

The ideas come from research on selective labels, such as [this paper on retraining with them](https://arxiv.org/abs/2610.08272).

## Limits

- Exploration means knowingly letting some risky cases through. In lending and similar fields it may need legal and fairness review first.
- It assumes that exploration was really random. If staff picked the cases, the verdict is not valid.
- It compares approve and block decisions, not scores, and assumes that customers do not change their behaviour.
- The benchmark uses one dataset, one split and one pair of costs.

The dataset is by I-Cheng Yeh, UCI Machine Learning Repository, licensed CC BY 4.0. [`build_data.py`](examples/build_data.py) recreates the decisions from it.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

CI runs these checks on Linux and Windows with Python 3.11 and 3.13, then builds the package and runs it in a clean environment. Pushing a `v*` tag publishes a GitHub release.

## License

[MIT](LICENSE) © 2026 Chirag Dhunna
