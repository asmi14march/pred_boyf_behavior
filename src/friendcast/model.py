"""Features, training, honest evaluation, and forecasting."""

from collections import defaultdict

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import OPTIONAL_COLUMNS

# Combined keys let a linear model learn habits separately for each friend.
CATEGORICAL = ["friend", "friend_daytype", "friend_daypart", "friend_activity"]
NUMERIC = ["notice_days", "past_rate", "recent_rate"]
RECENT = 5
BIG_GROUP = 5


def _optional(friend, group_size=None, energy=None):
    """Psychology features, present only if the log records them."""
    out = {}
    if group_size is not None:
        size = "big" if group_size >= BIG_GROUP else "small"
        out["friend_group"] = f"{friend}|{size}"
    if energy is not None:
        out["energy"] = energy
    return out


def daypart(hour):
    return "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"


def _smoothed(outcomes):
    """Join rate shrunk toward 0.5, so short histories are not overtrusted."""
    return (sum(outcomes) + 1) / (len(outcomes) + 2)


def _row(when, friend, activity, notice_days, history):
    return {
        "friend": friend,
        "friend_daytype": f"{friend}|{'weekend' if when.dayofweek >= 5 else 'weekday'}",
        "friend_daypart": f"{friend}|{daypart(when.hour)}",
        "friend_activity": f"{friend}|{activity}",
        "notice_days": notice_days,
        "past_rate": _smoothed(history),
        "recent_rate": _smoothed(history[-RECENT:]),
    }


def build_features(log):
    """Features for each invite, using only invites strictly before it."""
    history = defaultdict(list)
    rows = []
    for _, same_time in log.sort_values("when", kind="stable").groupby("when"):
        for r in same_time.itertuples():
            row = _row(r.when, r.friend, r.activity, r.notice_days, history[r.friend])
            extra = {c: getattr(r, c) for c in OPTIONAL_COLUMNS if c in log}
            rows.append(row | _optional(r.friend, **extra))
        for r in same_time.itertuples():
            history[r.friend].append(int(r.joined))
    return pd.DataFrame(rows)


def make_model(X, neural_seed=None):
    categorical = [c for c in CATEGORICAL + ["friend_group"] if c in X]
    numeric = [c for c in NUMERIC + ["energy"] if c in X]
    return make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), categorical),
            (StandardScaler(), numeric),
        ),
        LogisticRegression(C=0.5, max_iter=1000)
        if neural_seed is None
        else MLPClassifier(
            (64, 32), early_stopping=True, max_iter=1000, random_state=neural_seed
        ),
    )


def fit(log):
    log = log.sort_values("when", kind="stable")
    if log["joined"].nunique() < 2:
        raise ValueError("need both joined and declined invites to learn from")
    X = build_features(log)
    return make_model(X).fit(X, log["joined"])


def evaluate(log, test_fraction=0.25, neural=False):
    """Train on the past, test on the future, compare with a simple baseline."""
    log = log.sort_values("when", kind="stable").reset_index(drop=True)
    X, y = build_features(log), log["joined"]
    cutoff = log["when"].iloc[int(len(log) * (1 - test_fraction))]
    train, test = log["when"] < cutoff, log["when"] >= cutoff
    if y[train].nunique() < 2 or y[test].nunique() < 2:
        raise ValueError("not enough data for a past/future split")

    p_model = make_model(X).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    # Baseline: "they will do what they have usually done".
    predictions = {"model": p_model, "baseline": X.loc[test, "past_rate"]}
    if neural:
        # Small networks vary by random start, so average five of them.
        nets = [make_model(X, seed).fit(X[train], y[train]) for seed in range(5)]
        predictions["neural"] = sum(m.predict_proba(X[test])[:, 1] for m in nets) / 5
    return pd.DataFrame(
        {
            name: {
                "roc_auc": roc_auc_score(y[test], p),
                "brier": brier_score_loss(y[test], p),
            }
            for name, p in predictions.items()
        }
    ).T


def forecast(log, friend, start, days=7, hours=(10, 15, 19)):
    """Rank upcoming slots and activities by the chance that a friend joins."""
    start = pd.Timestamp(start).normalize()
    log = log[log["when"] < start].sort_values("when", kind="stable")
    own = log[log["friend"] == friend]
    past = own["joined"].astype(int).tolist()
    if not past:
        raise ValueError(f"no history for {friend!r} before {start.date()}")

    # Future energy and group size are unknown, so assume the friend's typical values.
    typical = {c: own[c].median() for c in OPTIONAL_COLUMNS if past and c in log}
    extra = _optional(friend, **typical)
    slots = [
        (start + pd.Timedelta(days=d, hours=h), activity, d)
        for d in range(days)
        for h in hours
        for activity in sorted(log["activity"].unique())
    ]
    X = pd.DataFrame([_row(w, friend, a, d, past) | extra for w, a, d in slots])
    out = pd.DataFrame(slots, columns=["when", "activity", "notice_days"])
    out["p_join"] = fit(log).predict_proba(X)[:, 1]
    return out.sort_values("p_join", ascending=False).reset_index(drop=True)
