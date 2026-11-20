import datetime as dt

from ctc.data.splits import check_no_leakage, gap_days, load_splits, split_of_window
from ctc.utils.repro import REPO_ROOT, load_yaml

CFG = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")


def test_configured_splits_have_no_leakage():
    splits = load_splits(CFG)
    assert check_no_leakage(splits, CFG["min_gap_days"]) == []


def test_wayanad_excluded_from_train():
    splits = load_splits(CFG)
    for a, b in splits["train"]:
        assert not (a <= dt.date(2024, 7, 30) <= b)
    assert split_of_window(splits, dt.datetime(2024, 7, 30, 6), dt.datetime(2024, 7, 30, 11)) == "case_wayanad"


def test_test_split_is_after_val_with_gap():
    s = load_splits(CFG)
    assert gap_days(s["val"][-1], s["test"][0]) >= 1


def test_detects_overlap_and_small_gap():
    bad = {"train": [(dt.date(2025, 6, 1), dt.date(2025, 6, 30))],
           "val": [(dt.date(2025, 6, 30), dt.date(2025, 7, 10))],
           "test": [(dt.date(2025, 7, 11), dt.date(2025, 7, 20))]}
    errs = check_no_leakage(bad, 1)
    assert len(errs) == 2   # overlap train/val and zero-gap val/test


def test_window_crossing_boundary_is_dropped():
    s = load_splits(CFG)
    start = dt.datetime(2025, 7, 31, 22, 0)
    end = start + dt.timedelta(hours=5)   # crosses into the 1 Aug gap day
    assert split_of_window(s, start, end) is None
    assert split_of_window(s, dt.datetime(2025, 8, 10), dt.datetime(2025, 8, 10, 5)) == "test"
