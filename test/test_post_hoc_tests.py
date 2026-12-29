from collections.abc import Callable

import numpy as np
import pytest
from scipy.special import stdtrit
from scipy.stats import studentized_range
from statsmodels.stats.libqsturng import psturng
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from StatsTest import post_hoc_tests
from StatsTest.post_hoc_tests import duncan_multiple_range_test, dunnett_test, tukey_range_test


class TestPostHocTest:
    # Tukey Range Test

    def test_tukeyRangeTest_kLessTwo_Error(self) -> None:
        sample_data = [1, 2, 3, 4]
        with pytest.raises(AttributeError, match="Need at least two groups to perform Tukey Range Test"):
            tukey_range_test(sample_data)

    def test_tukeyRangeTest_pResult(self) -> None:
        x1, x2, x3 = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]
        results = tukey_range_test(x1, x2, x3)
        model = pairwise_tukeyhsd(x1 + x2 + x3, groups=[0] * 5 + [1] * 5 + [2] * 5)
        p_vals = psturng(np.abs(model.meandiffs / model.std_pairs), len(model.groupsunique), model.df_total)
        for i in range(3):
            assert pytest.approx(p_vals[i]) == results[i][2]

    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10])
    def test_critical_table_dimensions(self, alpha: float) -> None:
        dunnett = post_hoc_tests._dunnett_critical_values(alpha)
        duncan = post_hoc_tests._duncan_critical_values(alpha)
        assert dunnett.shape == (26, 20)
        assert duncan.shape == (25, 35)
        for table in (dunnett, duncan):
            assert np.all(np.isfinite(table))
            assert np.all(np.diff(table, axis=1) >= 0)

        # The first column reduces to a two-sided t critical value. Check every
        # row label, allowing for the precision of the printed tables.
        dfs = [*range(1, 21), 30, 40, 60]
        duncan_t = stdtrit([*dfs, 120, np.inf], 1 - alpha / 2)
        dunnett_t = stdtrit([*dfs, 80, 120, np.inf], 1 - alpha / 2)
        np.testing.assert_allclose(duncan[:, 0], np.sqrt(2) * duncan_t, rtol=5e-4)
        np.testing.assert_allclose(dunnett[:, 0], dunnett_t, atol=5e-4)

    def test_critical_table_alignment(self) -> None:
        # Check inside each shifted row, not just the last column.
        dunnett = post_hoc_tests._dunnett_critical_values(0.01)
        assert dunnett[0, 6] == 125.967
        assert dunnett[0, -1] == 153.476
        assert dunnett[23, 0] == 2.639  # 80 degrees of freedom
        assert post_hoc_tests._dunnett_critical_values(0.05)[0, 2] == 20.034
        duncan = post_hoc_tests._duncan_critical_values(0.01)
        assert duncan[7, 0] == 4.745  # 8 degrees of freedom
        assert duncan[7, -1] == 5.317

    def test_duncan_low_df_ranges(self) -> None:
        table = post_hoc_tests._duncan_critical_values(0.10)
        ranges = np.arange(2, 6)
        quantile: Callable[[np.ndarray, np.ndarray, int], np.ndarray] = studentized_range.ppf
        for df in (3, 4):
            expected = quantile(0.9 ** (ranges - 1), ranges, df)
            np.testing.assert_allclose(table[df - 1, :4], np.maximum.accumulate(expected), atol=5e-4)

    @pytest.mark.parametrize("alpha", [np.float32(0.05), np.array(0.05)])
    def test_numpy_alpha(self, alpha: float) -> None:
        group = np.arange(3)
        np.testing.assert_array_equal(dunnett_test(group, alpha, group, group + 10), [False, True])
        np.testing.assert_array_equal(duncan_multiple_range_test(alpha, group, group + 10), [[1, 0]])

    def test_dunnett_nineteen_treatments(self) -> None:
        # With unit standard error, 3.205 is between the 19- and 20-treatment cutoffs.
        control = np.array([-1.0, 1.0]) / np.sqrt(2)
        groups = [control + 3.205] * 19
        assert np.all(dunnett_test(control, 0.05, *groups))

    def test_dunnett_treatment_limit(self) -> None:
        control = np.array([-1.0, 1.0]) / np.sqrt(2)
        # With 20 treatments and a control, df = 21. The df = 20 cutoff is 3.215.
        assert not np.any(dunnett_test(control, 0.05, *[control + 3.205] * 20))

    def test_dunnett_too_many_treatments(self) -> None:
        control = [0, 1]
        with pytest.raises(ValueError, match="at most 20 treatment"):
            dunnett_test(control, 0.05, *[control] * 21)

    def test_no_residual_degrees_of_freedom(self) -> None:
        with pytest.raises(ValueError, match="residual degree of freedom"):
            dunnett_test([0], 0.05, [1], [2])
        with pytest.raises(ValueError, match="residual degree of freedom"):
            duncan_multiple_range_test(0.05, [0], [1])

    @pytest.mark.parametrize(
        ("n", "statistic", "significant"),
        [
            (8, 2.35, False),  # df = 21 uses 2.379 (df = 20). The next cutoff is 2.321.
            (11, 2.35, True),  # df = 30 exactly
            (28, 2.245, False),  # df = 81: Dunnett has a row at 80
            (42, 2.225, False),  # df = 123 uses the last finite row at 120
        ],
    )
    def test_dunnett_df_cutoff(self, n: int, statistic: float, significant: bool) -> None:
        control = np.arange(n)
        se = np.sqrt(2 * np.var(control, ddof=1) / n)
        result = dunnett_test(control, 0.05, control, control + statistic * se)
        np.testing.assert_array_equal(result, [False, significant])

    @pytest.mark.parametrize(("n", "row_df"), [(12, 20), (16, 30), (41, 60), (61, 120), (62, 120)])
    def test_duncan_df_cutoff(self, monkeypatch: pytest.MonkeyPatch, n: int, row_df: int) -> None:
        # Isolate the row choice from the standard error calculation. Only the
        # expected row prevents rejection. Duncan has no row at df = 80.
        dfs = [*range(1, 21), 30, 40, 60, 120, np.inf]
        table = np.zeros((len(dfs), 1))
        table[dfs.index(row_df), 0] = np.inf
        monkeypatch.setattr(post_hoc_tests, "_duncan_critical_values", lambda alpha: table)
        group = np.arange(n)
        assert duncan_multiple_range_test(0.05, group, group + 1) == []

    def test_dunnett_large_df(self) -> None:
        group = np.arange(42)
        np.testing.assert_array_equal(dunnett_test(group, 0.01, group, group + 100), [False, True])

    def test_duncan_large_df(self) -> None:
        group = np.arange(62)
        np.testing.assert_array_equal(duncan_multiple_range_test(0.01, group, group + 100), [[1, 0]])

    # Dunnett Test

    def test_dunnetTest_kLessTwo_Error(self) -> None:
        control = [10, 10, 10]
        d1 = [10, 20, 30]
        with pytest.raises(AttributeError, match="Cannot run Dunnett Test with less than two groups"):
            dunnett_test(control, 0.05, d1)

    def test_dunnettTest_alphaWrong_Error(self) -> None:
        control = [10, 10, 10]
        d1 = [10, 20, 30]
        with pytest.raises(ValueError, match="Alpha level not currently supported"):
            dunnett_test(control, 0.2, d1, d1)

    def test_dunnettTest_results(self) -> None:
        control = [55, 47, 48]
        p1 = [55, 64, 64]
        p2 = [55, 49, 52]
        p3 = [50, 44, 41]
        np.testing.assert_array_equal(dunnett_test(control, 0.05, p1, p2, p3), [True, False, False])

    def test_dunnettTest_moreResults(self) -> None:
        control = [51, 87, 50, 48, 79, 61, 53, 54]
        p1 = [82, 91, 92, 80, 52, 79, 73, 74]
        p2 = [79, 84, 74, 98, 63, 83, 85, 58]
        p3 = [85, 80, 65, 71, 67, 51, 63, 93]
        np.testing.assert_array_equal(dunnett_test(control, 0.05, p1, p2, p3), [True, True, False])

    # Duncan's New Multi-Range Test

    def test_duncanMultiRangeTest_kLessTwo_Error(self) -> None:
        d1 = [10, 20, 30]
        with pytest.raises(AttributeError, match="Cannot run Duncan Multi-Range Test with less than two groups"):
            duncan_multiple_range_test(0.05, d1)

    def test_duncanMultiRangeTest_alphaWrong_Error(self) -> None:
        d1 = [10, 20, 30]
        with pytest.raises(ValueError, match="Alpha level not currently supported"):
            duncan_multiple_range_test(0.2, d1, d1)

    def test_duncanMultiRangeTest_results(self) -> None:
        data_1, data_2, data_3 = [9, 14, 11], [20, 19, 23], [39, 38, 41]
        np.testing.assert_array_equal(
            duncan_multiple_range_test(0.05, data_1, data_2, data_3),
            [np.array([2, 0]), np.array([2, 1]), np.array([1, 0])],
        )

    def test_duncanMultiRangeTest_moreResults(self) -> None:
        data_1, data_2, data_3, data_4, data_5 = (
            [10, 10, 10, 10, 9],
            [15, 15, 15, 15, 17],
            [20, 20, 20, 20, 8],
            [22, 22, 22, 22, 20],
            [10, 10, 10, 10, 14],
        )
        np.testing.assert_array_equal(
            duncan_multiple_range_test(0.05, data_1, data_2, data_3, data_4, data_5),
            [
                np.array([3, 0]),
                np.array([3, 4]),
                np.array([3, 1]),
                np.array([2, 0]),
                np.array([2, 4]),
                np.array([1, 0]),
            ],
        )


if __name__ == "__main__":
    pytest.main()
