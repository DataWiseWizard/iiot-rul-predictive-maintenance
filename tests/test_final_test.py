import numpy as np
import pandas as pd
import pytest

from rul_pm.evaluation.final_test import (
    bootstrap_cuts_ci,
    load_test_truth,
    make_test_cuts,
    metric_values,
)


def test_load_test_truth_aligns_by_unit(tmp_path) -> None:
    p = tmp_path / "RUL.txt"
    p.write_text("30\n200\n")

    s = load_test_truth(p, units=[2, 1])

    assert s.loc[1] == 30.0
    assert s.loc[2] == 200.0


def test_load_test_truth_rejects_count_mismatch(tmp_path) -> None:
    p = tmp_path / "RUL.txt"
    p.write_text("30\n")

    with pytest.raises(ValueError):
        load_test_truth(p, units=[1, 2])


def test_make_test_cuts_uses_last_cycle_and_caps() -> None:
    rows = []
    for unit, n in [(1, 5), (2, 8)]:
        for cycle in range(1, n + 1):
            rows.append({"unit": unit, "cycle": cycle})

    df = pd.DataFrame(rows)
    truth = pd.Series([30.0, 200.0], index=[1, 2])

    cuts = make_test_cuts(df, truth)

    assert cuts["cycle"].tolist() == [5, 8]
    assert cuts["rul_raw"].tolist() == [30.0, 200.0]
    assert cuts["rul"].tolist() == [30.0, 125.0]


def test_metric_values_hand_checked() -> None:
    y = [10.0, 20.0]
    p = [15.0, 10.0]

    m = metric_values(y, p)

    # d = [+5, -10] -> cost = (3*5 + 10) / 2 = 12.5
    assert m["cost_r3"] == pytest.approx(12.5)
    assert m["tail_share"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(7.5)
    assert m["rmse"] == pytest.approx(np.sqrt(62.5))
    assert m["late_fraction"] == pytest.approx(0.5)
    assert m["mean_late_error"] == pytest.approx(5.0)


def test_bootstrap_is_deterministic_and_brackets_point() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(5, 125, size=40).astype(float)
    p = np.clip(y + rng.normal(0, 12, size=40), 0, 125)

    a = bootstrap_cuts_ci(y, p, n_boot=200, seed=0)
    b = bootstrap_cuts_ci(y, p, n_boot=200, seed=0)

    pd.testing.assert_frame_equal(a, b)

    for row in a.itertuples(index=False):
        assert row.ci_low <= row.ci_high
