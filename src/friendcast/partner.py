"""Shared daily check-ins for a couple: forecast how close each person will feel.

Both people opt in and each rates only their own day. Nothing is guessed about
someone else's feelings.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ConsentError

PEOPLE = ["me", "partner"]
COLUMNS = ["date", "person", "closeness", "stress", "sleep_hours", "hours_together"]
FEATURES = [
    "closeness", "closeness_week", "stress", "other_stress", "sleep_hours", "hours_together",
]
# Optional measurements, used by science.py. Each person logs only their own.
OPTIONAL = ["hrv_ms", "caffeine_cups", "steps_k", "novelty", "positives", "negatives"]
MIN_DAYS = 30


def load_checkins(path, consent_path):
    consent = pd.read_csv(consent_path)
    if not {"person", "consented"} <= set(consent.columns):
        raise ValueError("consent file needs columns: person, consented")
    yes = consent["consented"].astype(str).str.strip().str.lower() == "yes"
    if not set(PEOPLE) <= set(consent.loc[yes, "person"]):
        raise ConsentError("both 'me' and 'partner' must have opted in")

    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"check-ins are missing columns: {sorted(missing)}")
    df = df[COLUMNS + [c for c in OPTIONAL if c in df]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if df.isna().any().any():
        raise ValueError("check-ins have empty cells")
    if set(df["person"]) != set(PEOPLE):
        raise ValueError("'person' must be 'me' and 'partner', with rows for both")
    if not df[["closeness", "stress"]].stack().between(1, 5).all():
        raise ValueError("'closeness' and 'stress' must be between 1 and 5")
    counts = [c for c in OPTIONAL if c in df]
    if counts and (df[counts] < 0).any().any():
        raise ValueError("optional measurements can't be negative")
    if df.duplicated(["date", "person"]).any():
        raise ValueError("only one check-in per person per day")
    return df.sort_values(["person", "date"]).reset_index(drop=True)


def build(df):
    """Today's features and tomorrow's closeness (empty if not logged yet)."""
    other = df[["date", "person", "stress"]].rename(columns={"stress": "other_stress"})
    other["person"] = other["person"].map({"me": "partner", "partner": "me"})
    out = df.merge(other, on=["date", "person"])  # days when both checked in

    tomorrow = df[["date", "person", "closeness"]].rename(columns={"closeness": "target"})
    tomorrow["date"] -= pd.Timedelta(days=1)
    out = out.merge(tomorrow, on=["date", "person"], how="left")

    out = out.sort_values(["person", "date"]).reset_index(drop=True)
    out["closeness_week"] = out.groupby("person")["closeness"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    return out


def fit_ridge(rows, features=FEATURES):
    if len(rows) < MIN_DAYS:
        raise ValueError(f"need at least {MIN_DAYS} usable days per person")
    return make_pipeline(StandardScaler(), Ridge(5.0)).fit(rows[features], rows["target"])


def evaluate(df, test_fraction=0.25):
    """Average error in rating points on the most recent days, per person."""
    results = {}
    for person, rows in build(df).dropna(subset=["target"]).groupby("person"):
        cut = int(len(rows) * (1 - test_fraction))
        train, test = rows.iloc[:cut], rows.iloc[cut:]
        model = fit_ridge(train)
        results[person] = {
            "model": mean_absolute_error(test["target"], model.predict(test[FEATURES])),
            "same_as_today": mean_absolute_error(test["target"], test["closeness"]),
            "usual_level": mean_absolute_error(
                test["target"], np.full(len(test), train["target"].mean())
            ),
        }
    return pd.DataFrame(results).T


def forecast(df):
    """Closeness forecast for the day after each person's latest usable check-in."""
    out = []
    for person, rows in build(df).groupby("person"):
        known = rows.dropna(subset=["target"])
        model = fit_ridge(known)
        latest = rows.iloc[[-1]]
        weights = pd.Series(model[-1].coef_, index=FEATURES)
        strongest = weights.reindex(weights.abs().sort_values(ascending=False).index)[:3]
        out.append(
            {
                "person": person,
                "for_day": (latest["date"].iloc[0] + pd.Timedelta(days=1)).date(),
                "closeness": float(np.clip(model.predict(latest[FEATURES])[0], 1, 5)),
                "usual": known["target"].mean(),
                "strongest_links": ", ".join(
                    f"{name} ({'+' if w > 0 else '-'})" for name, w in strongest.items()
                ),
            }
        )
    return pd.DataFrame(out)


def make_partner_demo(out_dir, days=240, seed=0):
    """Synthetic check-ins for an invented couple with planted links."""
    rng = np.random.default_rng(seed)
    close = {p: 3.0 for p in PEOPLE}
    rows = []
    for day in pd.date_range("2026-01-01", periods=days):
        together = float(rng.integers(0, 6))
        stress = {p: int(rng.integers(1, 6)) for p in PEOPLE}
        novelty = int(rng.random() < 0.3)
        today = dict(close)
        for i, p in enumerate(PEOPLE):
            other = PEOPLE[1 - i]
            hrv = float(np.clip(rng.normal(55, 12), 20, 110).round())
            caffeine, steps = int(rng.integers(0, 5)), round(float(rng.uniform(2, 14)), 1)
            good, bad = int(rng.poisson(5)), int(rng.poisson(1.5))
            sleep = float(np.clip(rng.normal(7, 1), 4, 10).round(1))
            rows.append([day.date(), p, int(today[p]), stress[p], sleep, together,
                         hrv, caffeine, steps, novelty, good, bad])
            level = (
                3.2
                + 0.35 * (today[p] - 3)
                + 0.2 * (today[other] - 3)
                - 0.35 * (stress[p] - 3)
                - 0.2 * (stress[other] - 3)
                + 0.25 * (together - 2.5)
                + 0.02 * (hrv - 55)
                + 0.5 * (novelty - 0.3)
                + 0.35 * (np.log((good + 1) / (bad + 1)) - 0.9)
                # caffeine, steps and the moon are deliberately given no effect
                + rng.normal(0, 0.5)
            )
            close[p] = float(np.clip(round(level), 1, 5))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS + OPTIONAL).to_csv(out / "checkins.csv", index=False)
    pd.DataFrame({"person": PEOPLE, "consented": "yes"}).to_csv(
        out / "partner_consent.csv", index=False
    )
    return out / "checkins.csv", out / "partner_consent.csv"
