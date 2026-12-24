import pandas as pd
import pytest

from friendcast.data import ConsentError, load_log, make_demo
from friendcast.model import build_features, evaluate, forecast
from friendcast.reflect import load_journal, report, summarise


@pytest.fixture
def paths(tmp_path):
    return make_demo(tmp_path)


@pytest.fixture
def log(paths):
    return load_log(*paths)


def test_refuses_anyone_without_opt_in(paths):
    log_path, consent_path = paths
    consent = pd.read_csv(consent_path)
    consent.loc[consent["friend"] == "friend_a", "consented"] = "no"
    consent.to_csv(consent_path, index=False)
    with pytest.raises(ConsentError, match="friend_a"):
        load_log(log_path, consent_path)


def test_features_do_not_see_the_future(log):
    changed = log.copy()
    cut = changed["when"].iloc[600]
    later = changed["when"] >= cut
    changed.loc[later, "joined"] = 1 - changed.loc[later, "joined"]
    upto = int((log["when"] <= cut).sum())
    pd.testing.assert_frame_equal(
        build_features(log).iloc[:upto], build_features(changed).iloc[:upto]
    )


def test_model_beats_baseline_on_planted_habits(log):
    scores = evaluate(log)
    assert scores.loc["model", "roc_auc"] > scores.loc["baseline", "roc_auc"]
    assert scores.loc["model", "brier"] < scores.loc["baseline", "brier"]


def test_forecast_recovers_planted_favourite(log):
    result = forecast(log, "friend_a", "2026-01-01")
    assert result["p_join"].between(0, 1).all()
    assert result.loc[0, "activity"] == "food"
    assert result.loc[0, "when"].dayofweek >= 5


def test_unknown_friend_is_an_error(log):
    with pytest.raises(ValueError, match="no history"):
        forecast(log, "stranger", "2026-01-01")


def test_psychology_columns_are_optional_and_help(log):
    plain = log.drop(columns=["group_size", "energy"])
    full_auc = evaluate(log).loc["model", "roc_auc"]
    assert full_auc > evaluate(plain).loc["model", "roc_auc"]
    assert len(forecast(plain, "friend_a", "2026-01-01")) > 0


def _journal(tmp_path, rows):
    path = tmp_path / "journal.csv"
    columns = ["when", "side", "behaviour", "repaired"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return load_journal(path)


def test_reflect_counts_both_sides(tmp_path):
    rows = [["2026-01-01", "them", "cancelled", 1]] * 18
    rows += [["2026-01-05", "them", "guilt_trip", 0], ["2026-01-20", "them", "lied", 1]]
    rows += [["2026-01-06", "me", "silent_treatment", 0]]
    journal = _journal(tmp_path, rows)
    them = summarise(journal)["them"]
    assert (them["pressure"], them["weeks"], them["repaired"]) == (2, 2, 1)
    assert them["low"] < 0.10 < them["high"]
    text = report(journal)
    assert "share 10%" in text and "too few entries" in text


def test_reflect_flags_a_threat_regardless_of_share(tmp_path):
    rows = [["2026-01-01", "them", "helped", 0]] * 99 + [["2026-01-02", "them", "threat", 0]]
    assert "matters on its own" in report(_journal(tmp_path, rows))


def test_neural_option_is_scored_too(log):
    scores = evaluate(log, neural=True)
    assert scores.loc["neural", "roc_auc"] > scores.loc["baseline", "roc_auc"]
