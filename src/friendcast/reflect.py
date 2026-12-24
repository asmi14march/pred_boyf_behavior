"""Summarise your own journal: everyday friction versus pressure tactics.

This describes logged behaviours. It cannot measure intent, so it never labels a
person. The two lists are a plain-language grouping, not a validated scale.
"""

import math

import pandas as pd

JOURNAL_COLUMNS = ["when", "side", "behaviour", "repaired"]
# Things most friendships contain, even when they are annoying.
EVERYDAY = {
    "kept_plan", "helped", "asked_favour", "said_no", "disagreed",
    "persuaded_openly", "cancelled", "late_reply", "forgot", "snapped",
}
# Things that push someone by guilt, fear or confusion instead of open reasons.
PRESSURE = {
    "guilt_trip", "silent_treatment", "repeated_after_no", "denied_event",
    "lied", "cut_off_from_others", "threat",
    # More specific to a partner:
    "checked_phone", "tracked_location", "controlled_money",
    "controlled_choices", "pressured_intimacy", "physical_harm",
}
# One of these matters by itself, however rare it is in the journal.
SERIOUS = {"threat", "pressured_intimacy", "physical_harm"}
MIN_ENTRIES = 20


def load_journal(path):
    journal = pd.read_csv(path)
    missing = set(JOURNAL_COLUMNS) - set(journal.columns)
    if missing:
        raise ValueError(f"journal is missing columns: {sorted(missing)}")
    journal["when"] = pd.to_datetime(journal["when"])
    if journal[JOURNAL_COLUMNS].isna().any().any():
        raise ValueError("journal has empty cells")
    if not journal["side"].isin(["me", "them"]).all():
        raise ValueError("'side' must be 'me' or 'them' (no names needed)")
    if not journal["repaired"].isin([0, 1]).all():
        raise ValueError("'repaired' must be 0 or 1")
    unknown = sorted(set(journal["behaviour"]) - EVERYDAY - PRESSURE)
    if unknown:
        raise ValueError(f"unknown behaviours: {unknown}")
    return journal


def wilson(k, n, z=1.96):
    """95% interval for a proportion that behaves well for small counts."""
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def summarise(journal):
    """Per side: how often, how spread out, and how often it was put right."""
    out = {}
    for side, rows in journal.groupby("side"):
        pressure = rows[rows["behaviour"].isin(PRESSURE)]
        low, high = wilson(len(pressure), len(rows))
        out[side] = {
            "entries": len(rows),
            "pressure": len(pressure),
            "share": len(pressure) / len(rows),
            "low": low,
            "high": high,
            "weeks": pressure["when"].dt.to_period("W").nunique(),
            "repaired": int(pressure["repaired"].sum()),
            "kinds": pressure["behaviour"].value_counts().to_dict(),
        }
    return out


def report(journal):
    lines = []
    for side, s in summarise(journal).items():
        lines.append(f"{side}: {s['pressure']} of {s['entries']} entries were pressure tactics")
        if s["entries"] < MIN_ENTRIES:
            lines.append(f"  too few entries for a percentage (need {MIN_ENTRIES})")
        else:
            lines.append(f"  share {s['share']:.0%} (95% range {s['low']:.0%}-{s['high']:.0%})")
        if s["pressure"]:
            kinds = ", ".join(f"{k} x{n}" for k, n in s["kinds"].items())
            lines.append(f"  in {s['weeks']} different weeks; put right {s['repaired']} times")
            lines.append(f"  {kinds}")
    if ((journal["side"] == "them") & journal["behaviour"].isin(SERIOUS)).any():
        lines.append(
            "A threat, physical harm or pressure for intimacy matters on its own, "
            "whatever the percentages say. It isn't yours to fix alone: consider "
            "talking to someone you trust or a local support service."
        )
    lines.append(
        "This is your side of the story, and bad moments are easier to remember. "
        "It shows patterns to talk about, not anyone's intent."
    )
    return "\n".join(lines)
