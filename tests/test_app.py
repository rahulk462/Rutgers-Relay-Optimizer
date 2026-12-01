from pathlib import Path

import pytest

from model import RELAYS

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.parametrize("relay", list(RELAYS))
def test_app_runs_for_each_relay(relay):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.selectbox[0].set_value(relay).run()
    assert not at.exception
    assert not at.error
    assert any("Fastest lineup" in h.value for h in at.subheader)


def test_app_compares_preferred_lineup():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    picks = ["Andre Lyons", "Marcus Hale", "Theo Okafor", "Devon Price"]
    pref_boxes = [sb for sb in at.selectbox if sb.label == "Your lineup"]
    for box, name in zip(pref_boxes, picks):
        box.set_value(name)
    at.run()
    assert not at.exception
    assert any("slower" in w.value for w in at.warning)


def test_meet_mode_runs_and_respects_rules():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Whole meet").run()
    assert not at.exception
    assert not at.error
    assert any("Fastest meet plan" in h.value for h in at.subheader)
    overlap = next(m for m in at.multiselect if m.label == "Relays that overlap")
    overlap.set_value(["4x100 + 4x400"]).run()
    assert not at.exception
    assert not at.error
    runs = next(df for df in at.dataframe if "relays run" in df.value.columns).value
    for _, row in runs.iterrows():
        assert row["relays run"] <= row["relays allowed"]
        assert not ("4x100" in row["relays"] and "4x400" in row["relays"])
    # Sample roster: Theo Okafor is entered in 3 individual events, so 1 relay at most.
    assert runs.set_index("runner").at["Theo Okafor", "relays allowed"] == 1


def test_meet_mode_reports_impossible_meet():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Whole meet").run()
    at.number_input[0].set_value(1).run()
    assert not at.exception
    assert any("No meet plan possible" in e.value for e in at.error)
