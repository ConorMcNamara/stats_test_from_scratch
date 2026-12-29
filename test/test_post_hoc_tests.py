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
                np.array([3, 2]),
                np.array([2, 0]),
                np.array([2, 4]),
                np.array([1, 0]),
                np.array([1, 4]),
            ],
        )

    def test_duncan_standard_error_scale(self) -> None:
        # Each group has mean 0 and sum of squares 20 (n = 5), so msw = 5 and se = sqrt(msw / n) = 1.
        # At df = 8 and alpha = 0.05, R_2 = r_2 = 3.261 (vs. ~4.612 with an extra sqrt(2) factor).
        base = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        assert duncan_multiple_range_test(0.05, base, base + 3.25) == []
        np.testing.assert_array_equal(duncan_multiple_range_test(0.05, base, base + 3.27), [[1, 0]])

    def test_duncan_range_critical_value_order(self) -> None:
        # With k = 3 and n = 5 (df = 12, se = 1.0) at alpha = 0.05: R_2 = 3.082 and R_3 = 3.225.
        base = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])

        # Widest span (3.15) lies between R_2 and R_3: compared against R_3, so not significant.
        assert duncan_multiple_range_test(0.05, base + 1.5, base + 3.15, base) == []

        # Adjacent spans (3.15) lie between R_2 and R_3 while the widest span (6.30) exceeds R_3:
        # adjacent gaps are compared against R_2, so all three pairs are significant.
        np.testing.assert_array_equal(
            duncan_multiple_range_test(0.05, base + 3.15, base, base + 6.30),
            [[2, 1], [2, 0], [0, 1]],
        )

    def test_duncan_montgomery_cotton_example(self) -> None:
        # Published worked example: Montgomery, Design and Analysis of Experiments (cotton weight percent).
        # df = 20, msw = 8.06, se = sqrt(8.06 / 5) ~= 1.2696; at alpha = 0.05:
        # R_2 ~= 3.745, R_3 ~= 3.932, R_4 ~= 4.050, R_5 ~= 4.133.
        # Means: [9.8, 15.4, 17.6, 21.6, 10.8]; all pairs differ except (2, 1) and (4, 0).
        cotton_15 = [7, 7, 15, 11, 9]
        cotton_20 = [12, 17, 12, 18, 18]
        cotton_25 = [14, 18, 18, 19, 19]
        cotton_30 = [19, 25, 22, 19, 23]
        cotton_35 = [7, 10, 11, 15, 11]
        np.testing.assert_array_equal(
            duncan_multiple_range_test(0.05, cotton_15, cotton_20, cotton_25, cotton_30, cotton_35),
            [[3, 0], [3, 4], [3, 1], [3, 2], [2, 0], [2, 4], [1, 0], [1, 4]],
        )


if __name__ == "__main__":
    pytest.main()
