"""
公平感引擎测试
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fairness_engine import (
    gini_coefficient,
    lorenz_curve,
    shapley_value,
    build_coalition_values,
    fairness_score,
    equality_score,
    equity_score,
    compute_all_fairness_metrics
)


class TestGiniCoefficient:
    """基尼系数测试"""

    def test_empty_distribution(self):
        assert gini_coefficient([]) == 0.0

    def test_complete_equality(self):
        # 完全平等分配
        dist = [100, 100, 100, 100]
        gini = gini_coefficient(dist)
        assert gini == pytest.approx(0.0, abs=0.01)

    def test_complete_inequality(self):
        # 完全不平等分配（一个人拿全部）
        dist = [400, 0, 0, 0]
        gini = gini_coefficient(dist)
        assert gini == pytest.approx(0.75, abs=0.1)

    def test_partial_inequality(self):
        # 部分不平等
        dist = [200, 150, 100, 50]
        gini = gini_coefficient(dist)
        assert 0.2 < gini < 0.4

    def test_two_person_equality(self):
        dist = [50, 50]
        assert gini_coefficient(dist) == pytest.approx(0.0, abs=0.01)


class TestLorenzCurve:
    """洛伦兹曲线测试"""

    def test_empty_distribution(self):
        pop, income = lorenz_curve([])
        assert pop == [0.0, 1.0]
        assert income == [0.0, 1.0]

    def test_complete_equality(self):
        # 完全平等时，洛伦兹曲线 = 对角线
        pop, income = lorenz_curve([100, 100, 100, 100])
        assert pop[-1] == 1.0
        assert income[-1] == 1.0

    def test_length(self):
        dist = [100, 200, 300, 400]
        pop, income = lorenz_curve(dist)
        assert len(pop) == len(income)
        assert len(pop) >= 2


class TestShapleyValue:
    """Shapley 值测试"""

    def test_two_players_equal_contribution(self):
        players = ["A", "B"]
        contributions = {"A": 1.0, "B": 1.0}
        values = build_coalition_values(players, contributions)
        shapley = shapley_value(players, values)

        # 平等贡献时，Shapley 值应该相等
        assert abs(shapley["A"] - shapley["B"]) < 0.01

    def test_three_players_proportional(self):
        players = ["A", "B", "C"]
        contributions = {"A": 1.0, "B": 1.0, "C": 1.0}
        values = build_coalition_values(players, contributions)
        shapley = shapley_value(players, values)

        # 平等贡献时，Shapley 值应该接近其贡献
        # 每人贡献 1.0，所以 Shapley 值约为 1.0
        assert abs(shapley["A"] - 1.0) < 0.1

    def test_shapley_sum_equals_total(self):
        players = ["A", "B", "C"]
        contributions = {"A": 10.0, "B": 20.0, "C": 30.0}
        values = build_coalition_values(players, contributions)
        shapley = shapley_value(players, values)

        # Shapley 值总和应该等于总贡献
        total_shapley = sum(shapley.values())
        total_contribution = sum(contributions.values())
        assert abs(total_shapley - total_contribution) < 0.01


class TestFairnessScore:
    """公平感评分测试"""

    def test_perfect_fairness(self):
        shapley = {"A": 100, "B": 200}
        actual = {"A": 100, "B": 200}

        score = fairness_score(shapley, actual)
        assert score == pytest.approx(100.0, abs=0.1)

    def test_complete_unfairness(self):
        shapley = {"A": 100, "B": 100}
        actual = {"A": 200, "B": 0}

        score = fairness_score(shapley, actual)
        # 分配完全不公平时，分数应该较低
        assert score <= 50

    def test_empty_input(self):
        assert fairness_score({}, {}) == 0.0


class TestEqualityAndEquity:
    """平等度和加权公平度测试"""

    def test_equality_complete_equality(self):
        dist = [100, 100, 100, 100]
        score = equality_score(dist)
        assert score == pytest.approx(100.0, abs=0.1)

    def test_equality_partial_inequality(self):
        dist = [400, 100, 100, 100]
        score = equality_score(dist)
        assert score < 100

    def test_equity_with_weights(self):
        dist = [100, 200, 300, 400]
        weights = [4, 3, 2, 1]  # 权重与分配相反，更公平
        score = equity_score(dist, weights)
        assert 0 < score <= 100

    def test_equity_without_weights(self):
        dist = [100, 200, 300, 400]
        score = equity_score(dist)
        assert 0 < score <= 100


class TestComputeAllMetrics:
    """综合指标计算测试"""

    def test_full_metrics(self):
        distribution = [100, 200, 300, 400]
        contributions = {"A": 100, "B": 200, "C": 300, "D": 400}
        actual = {"A": 100, "B": 200, "C": 300, "D": 400}

        metrics = compute_all_fairness_metrics(distribution, contributions, actual)

        assert "gini" in metrics
        assert "lorenz_curve" in metrics
        assert "equality" in metrics
        assert "equity" in metrics
        assert "shapley_values" in metrics
        assert "fairness_score" in metrics

    def test_minimal_metrics(self):
        distribution = [100, 100, 100, 100]
        metrics = compute_all_fairness_metrics(distribution)

        assert "gini" in metrics
        assert metrics["gini"] == pytest.approx(0.0, abs=0.01)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])