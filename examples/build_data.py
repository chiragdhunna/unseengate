"""Build the benchmark data from a public credit dataset.

"Default of credit card clients" (I-Cheng Yeh, UCI, CC BY 4.0) has the outcome of all
30,000 customers. We pretend that a current model blocked some of them, which lets us
compare every gate with the truth.

    uv run --with scikit-learn --with pandas python examples/build_data.py
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

APPROVE = 0.75
data = fetch_openml(data_id=42477, as_frame=True)
x, y = data.data.to_numpy(float), data.target.astype(int).to_numpy()
order = np.random.default_rng(0).permutation(len(x))
first, second, test = order[:3000], order[3000:16000], order[16000:]


def boosted(rows):
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, random_state=0).fit(
        x[rows], y[rows]
    )


def decide(model, rows):
    """Approve the safest 75%, with the cut-off taken from earlier customers."""
    cut = np.quantile(model.predict_proba(x[second])[:, 1], APPROVE)
    return model.predict_proba(x[rows])[:, 1] <= cut


simple = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(x[first], y[first])
strong = boosted(first)
pairs = {
    # A real improvement: more data and a better model than a simple champion.
    "upgrade": (simple, boosted(second)),
    # The usual shortcut: retrain only on customers the current model approved,
    # because nobody else has an outcome.
    "shortcut": (strong, boosted(second[decide(strong, second)])),
}
columns = {"bad": y[test]}
for name, models in pairs.items():
    old, new = (decide(m, test) for m in models)
    columns[f"{name}_champion"], columns[f"{name}_challenger"] = old, new
    p_old, p_new = (m.predict_proba(x[test])[:, 1] for m in models)
    gain = (new.astype(int) - old.astype(int)) * np.where(y[test] == 1, -1.0, 0.2)
    print(
        f"{name}: AUC on approved {roc_auc_score(y[test][old], p_old[old]):.3f} -> "
        f"{roc_auc_score(y[test][old], p_new[old]):.3f}, on everyone "
        f"{roc_auc_score(y[test], p_old):.3f} -> {roc_auc_score(y[test], p_new):.3f}, "
        f"true gain per 1,000 {1000 * gain.mean():+.1f}, newly approved {(new & ~old).mean():.3f} "
        f"of whom bad {y[test][new & ~old].mean():.3f}, newly blocked {(old & ~new).mean():.3f} "
        f"of whom bad {y[test][old & ~new].mean():.3f}"
    )
table = np.column_stack([c.astype(int) for c in columns.values()])
out = Path("src/unseengate/credit.csv")
np.savetxt(out, table, "%d", ",", header=",".join(columns), comments="", newline="\n")
