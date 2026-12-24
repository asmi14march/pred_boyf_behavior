"""Load invite logs, enforce consent, and generate synthetic demo data."""

from pathlib import Path

import numpy as np
import pandas as pd

LOG_COLUMNS = ["when", "friend", "activity", "notice_days", "joined"]
# Optional psychology columns. "energy" (1-5) is the friend's own rating, never a guess.
OPTIONAL_COLUMNS = ["group_size", "energy"]
ACTIVITIES = ["food", "movie", "sports", "study"]


class ConsentError(ValueError):
    """The log contains someone who has not opted in."""


def load_log(log_path, consent_path):
    """Read an invite log, refusing it if anyone in it has not opted in."""
    log = pd.read_csv(log_path)
    missing = set(LOG_COLUMNS) - set(log.columns)
    if missing:
        raise ValueError(f"log is missing columns: {sorted(missing)}")

    consent = pd.read_csv(consent_path)
    if not {"friend", "consented"} <= set(consent.columns):
        raise ValueError("consent file needs columns: friend, consented")
    said_yes = consent["consented"].astype(str).str.strip().str.lower() == "yes"
    allowed = set(consent.loc[said_yes, "friend"])
    refused = sorted(set(log["friend"]) - allowed)
    if refused:
        raise ConsentError(
            f"no opt-in recorded for: {', '.join(refused)}. "
            "Ask them first, or delete their rows."
        )

    log = log[LOG_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in log]].copy()
    log["when"] = pd.to_datetime(log["when"])
    if log.isna().any().any():
        raise ValueError("log has empty cells")
    if not log["joined"].isin([0, 1]).all():
        raise ValueError("'joined' must be 0 or 1")
    if "energy" in log and not log["energy"].between(1, 5).all():
        raise ValueError("'energy' must be between 1 and 5")
    return log.sort_values("when", kind="stable").reset_index(drop=True)


def make_demo(out_dir, n=1200, seed=0):
    """Write a synthetic log for invented friends with planted habits."""
    rng = np.random.default_rng(seed)
    # base log-odds, weekend effect, evening effect, favourite, big-group effect
    habits = {
        "friend_a": (-0.4, 1.6, 0.3, "food", 0.9),
        "friend_b": (0.2, -0.8, 1.2, "sports", 0.6),
        "friend_c": (-0.8, 0.4, -0.9, "study", -1.2),
        "friend_d": (0.5, 0.2, 0.8, "movie", -0.5),
    }
    start = pd.Timestamp("2025-01-01")
    rows = []
    for day in np.sort(rng.integers(0, 365, n)):
        friend = str(rng.choice(list(habits)))
        base, weekend, evening, favourite, big_group = habits[friend]
        when = start + pd.Timedelta(days=int(day), hours=int(rng.integers(9, 23)))
        activity = str(rng.choice(ACTIVITIES))
        notice = int(rng.integers(0, 8))
        group_size = int(rng.integers(2, 9))
        energy = int(rng.integers(1, 6))
        logit = (
            base
            + weekend * (when.dayofweek >= 5)
            + evening * (when.hour >= 17)
            + 1.3 * (activity == favourite)
            + 0.12 * (notice - 3)
            + big_group * (group_size >= 5)
            + 0.5 * (energy - 3)
        )
        joined = int(rng.random() < 1 / (1 + np.exp(-logit)))
        rows.append([when, friend, activity, notice, joined, group_size, energy])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = pd.DataFrame(rows, columns=LOG_COLUMNS + OPTIONAL_COLUMNS).sort_values("when")
    log.to_csv(out / "log.csv", index=False)
    pd.DataFrame({"friend": list(habits), "consented": "yes"}).to_csv(
        out / "consent.csv", index=False
    )
    return out / "log.csv", out / "consent.csv"
