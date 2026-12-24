"""Extra factors tested against nonsense controls, and a couple dynamics model."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .partner import FEATURES, OPTIONAL, build, fit_ridge

SYNODIC_MONTH = 29.530588
NEW_MOON = pd.Timestamp("2000-01-06 18:14")
N_NOISE = 20


def expand(df, seed=0):
    """Add derived factors and controls. Returns (rows, {factor: columns})."""
    rows = build(df)
    groups = {name: [name] for name in FEATURES}
    by_person = rows.groupby("person")

    # Derived from the basic check-ins, using today and earlier days only.
    rows["sleep_debt"] = by_person["sleep_hours"].transform(
        lambda s: (8 - s).clip(lower=0).rolling(7, min_periods=1).sum()
    )
    rows["volatility"] = by_person["closeness"].transform(
        lambda s: s.rolling(7, min_periods=2).std()
    ).fillna(0)
    rows["stress_product"] = (rows["stress"] - 3) * (rows["other_stress"] - 3)
    other = df[["date", "person", "closeness"]].rename(
        columns={"closeness": "other_closeness"}
    )
    other["person"] = other["person"].map({"me": "partner", "partner": "me"})
    rows = rows.merge(other, on=["date", "person"])
    for name in ["sleep_debt", "volatility", "stress_product", "other_closeness"]:
        groups[name] = [name]

    angle = 2 * np.pi * rows["date"].dt.dayofweek / 7
    rows["week_sin"], rows["week_cos"] = np.sin(angle), np.cos(angle)
    groups["weekly_rhythm"] = ["week_sin", "week_cos"]

    # Optional measurements.
    for name in OPTIONAL:
        if name in rows and name not in ("positives", "negatives"):
            groups[name] = [name]
    if {"positives", "negatives"} <= set(rows.columns):
        rows["positivity"] = np.log((rows["positives"] + 1) / (rows["negatives"] + 1))
        groups["positivity"] = ["positivity"]

    # Controls: these should not matter. If they seem to, distrust everything else.
    days = (rows["date"] - NEW_MOON) / pd.Timedelta(days=1)
    moon = 2 * np.pi * (days % SYNODIC_MONTH) / SYNODIC_MONTH
    rows["moon_sin"], rows["moon_cos"] = np.sin(moon), np.cos(moon)
    groups["moon_phase (control)"] = ["moon_sin", "moon_cos"]
    rng = np.random.default_rng(seed)
    for i in range(N_NOISE):
        # Two columns each, so cyclic factors (sine and cosine) get a fair rival.
        cols = [f"noise_{i}_a", f"noise_{i}_b"]
        rows[cols] = rng.normal(size=(len(rows), 2))
        groups[f"noise_{i}"] = cols
    return rows, groups


def scoreboard(df, test_fraction=0.25, repeats=50, seed=0):
    """How much worse do held-out predictions get when a factor is scrambled?

    Returns (table, errors). A factor passes only if it beats every noise factor.
    """
    rows, groups = expand(df, seed)
    real = [c for g, cols in groups.items() if not g.startswith("noise_") for c in cols]
    every = [c for cols in groups.values() for c in cols]
    rng = np.random.default_rng(seed)
    damage = {g: [] for g in groups}
    errors = []
    for _, person in rows.dropna(subset=["target"]).groupby("person"):
        cut = int(len(person) * (1 - test_fraction))
        train, test = person.iloc[:cut], person.iloc[cut:]
        y = test["target"]
        errors.append(
            {
                "basic": mean_absolute_error(
                    y, fit_ridge(train, FEATURES).predict(test[FEATURES])
                ),
                "extended": mean_absolute_error(
                    y, fit_ridge(train, real).predict(test[real])
                ),
            }
        )
        model = fit_ridge(train, every)
        base = mean_absolute_error(y, model.predict(test[every]))
        for g, cols in groups.items():
            total = 0.0
            for _ in range(repeats):
                scrambled = test[every].copy()
                scrambled[cols] = test[cols].to_numpy()[rng.permutation(len(test))]
                total += mean_absolute_error(y, model.predict(scrambled)) - base
            damage[g].append(total / repeats)

    mean = pd.Series({g: np.mean(v) for g, v in damage.items()})
    noise = mean[mean.index.str.startswith("noise_")]
    table = mean.drop(noise.index).sort_values(ascending=False).to_frame("importance")
    table["beats_noise"] = np.where(table["importance"] > noise.max(), "yes", "no")
    table.loc["best of 20 random factors"] = [noise.max(), "-"]
    return table, pd.DataFrame(errors).mean()


def _transition(now, following):
    X = np.column_stack([np.ones(len(now)), now])
    coef, *_ = np.linalg.lstsq(X, following, rcond=None)
    return coef[1:].T, coef[0]


def dynamics(df, n_boot=1000, seed=0):
    """Fit x(t+1) = A x(t) + b, where x = (my closeness, partner's closeness)."""
    wide = df.pivot(index="date", columns="person", values="closeness")
    wide = wide[["me", "partner"]].asfreq("D")
    pairs = pd.concat([wide, wide.shift(-1)], axis=1).dropna().to_numpy(float)
    if len(pairs) < 30:
        raise ValueError("need at least 30 pairs of consecutive days")
    now, following = pairs[:, :2], pairs[:, 2:]
    if (now.std(axis=0) == 0).any():
        raise ValueError("closeness never changes, so there are no dynamics to fit")
    A, b = _transition(now, following)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(pairs), len(pairs))
        boots.append(_transition(now[pick], following[pick])[0])
    low, high = np.percentile(boots, [2.5, 97.5], axis=0)

    labels = {
        "my inertia": (0, 0),
        "partner's inertia": (1, 1),
        "partner's pull on me": (0, 1),
        "my pull on partner": (1, 0),
    }
    table = pd.DataFrame(
        {name: {"estimate": A[i], "low": low[i], "high": high[i]} for name, i in labels.items()}
    ).T
    radius = float(np.abs(np.linalg.eigvals(A)).max())
    stable = radius < 1
    return {
        "table": table,
        "stable": stable,
        "resting": np.linalg.solve(np.eye(2) - A, b) if stable else None,
        "half_life_days": np.log(0.5) / np.log(radius) if 0 < radius < 1 else None,
    }


def dynamics_text(df):
    d = dynamics(df)
    lines = [d["table"].round(2).to_string()]
    if d["stable"]:
        me, partner = d["resting"]
        lines.append(f"resting point: me {me:.1f}, partner {partner:.1f}")
        if d["half_life_days"] is not None:
            lines.append(f"half of a good or bad spell fades in {d['half_life_days']:.1f} days")
    else:
        lines.append("no stable resting point in this data")
    return "\n".join(lines)


def scoreboard_text(df):
    table, errors = scoreboard(df)
    return (
        f"{table.round(3).to_string()}\n"
        f"average error: basic factors {errors['basic']:.2f}, "
        f"with extra factors {errors['extended']:.2f}"
    )
