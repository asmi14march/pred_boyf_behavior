import numpy as np
import pandas as pd
import pytest

from friendcast.partner import OPTIONAL, load_checkins, make_partner_demo
from friendcast.science import dynamics, expand, scoreboard


@pytest.fixture
def checkins(tmp_path):
    return load_checkins(*make_partner_demo(tmp_path))


def test_extra_factors_help_and_strong_planted_ones_pass(checkins):
    table, errors = scoreboard(checkins)
    assert errors["extended"] < errors["basic"]
    assert table.loc["stress", "beats_noise"] == "yes"


def test_optional_measurements_can_be_left_out(checkins):
    table, _ = scoreboard(checkins.drop(columns=OPTIONAL), repeats=5)
    assert "sleep_debt" in table.index and "hrv_ms" not in table.index


def test_factors_do_not_see_the_future(checkins):
    cut = pd.Timestamp("2026-05-01")
    full, groups = expand(checkins)
    early, _ = expand(checkins[checkins["date"] <= cut])
    cols = [c for g, cs in groups.items() if not g.startswith("noise") for c in cs]
    keys = ["person", "date"]
    a = full[full["date"] <= cut].sort_values(keys)[cols].reset_index(drop=True)
    b = early.sort_values(keys)[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_moon_phase_at_known_new_and_full_moons(checkins):
    # New moon 2026-02-17, full moon 2026-03-03.
    rows, _ = expand(checkins)
    moon = rows.drop_duplicates("date").set_index("date")["moon_cos"]
    assert moon["2026-02-17"] > 0.9 and moon["2026-03-03"] < -0.9


def test_dynamics_recovers_a_known_system():
    rng = np.random.default_rng(1)
    A, b = np.array([[0.5, 0.2], [0.1, 0.4]]), np.array([1.0, 1.5])
    x, rows = np.array([3.0, 3.0]), []
    for day in pd.date_range("2020-01-01", periods=3000):
        rows += [[day, "me", x[0]], [day, "partner", x[1]]]
        x = A @ x + b + rng.normal(0, 0.3, 2)
    d = dynamics(pd.DataFrame(rows, columns=["date", "person", "closeness"]), n_boot=50)
    assert d["table"]["estimate"].to_numpy() == pytest.approx([0.5, 0.4, 0.2, 0.1], abs=0.06)
    assert d["resting"] == pytest.approx(np.linalg.solve(np.eye(2) - A, b), abs=0.1)
