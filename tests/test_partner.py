import pandas as pd
import pytest

from friendcast.data import ConsentError
from friendcast.partner import build, evaluate, forecast, load_checkins, make_partner_demo
from friendcast.reflect import load_journal, report


@pytest.fixture
def paths(tmp_path):
    return make_partner_demo(tmp_path)


def test_both_people_must_opt_in(paths):
    pd.DataFrame({"person": ["me"], "consented": ["yes"]}).to_csv(paths[1], index=False)
    with pytest.raises(ConsentError):
        load_checkins(*paths)


def test_target_is_the_next_day_and_gaps_are_not_bridged(paths):
    df = load_checkins(*paths)
    gap = pd.Timestamp("2026-02-10")
    rows = build(df[df["date"] != gap])
    me = rows[rows["person"] == "me"].set_index("date")
    raw = df[df["person"] == "me"].set_index("date")
    assert pd.isna(me.loc[gap - pd.Timedelta(days=1), "target"])
    day = pd.Timestamp("2026-03-01")
    assert me.loc[day, "target"] == raw.loc[day + pd.Timedelta(days=1), "closeness"]


def test_model_beats_both_baselines_on_planted_links(paths):
    scores = evaluate(load_checkins(*paths))
    assert (scores["model"] < scores["same_as_today"]).all()
    assert (scores["model"] < scores["usual_level"]).all()


def test_forecast_covers_both_people(paths):
    result = forecast(load_checkins(*paths))
    assert set(result["person"]) == {"me", "partner"}
    assert result["closeness"].between(1, 5).all()


@pytest.mark.parametrize("behaviour", ["physical_harm", "pressured_intimacy"])
def test_one_serious_entry_is_flagged(tmp_path, behaviour):
    path = tmp_path / "journal.csv"
    path.write_text(f"when,side,behaviour,repaired\n2026-01-01,them,{behaviour},1\n")
    assert "matters on its own" in report(load_journal(path))
