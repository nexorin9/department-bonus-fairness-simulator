"""
博弈论引擎单元测试
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_models import Employee, Position, Department
from src.game_theory_engine import (
    build_payoff_matrix,
    build_coalition_payoff_matrix,
    nash_equilibrium,
    sequential_nash_solver,
    best_response,
    find_stable_distribution,
    compute_shapley_allocation,
    compute_mixed_equilibrium,
    analyze_game_stability,
    factorial,
    GameResult,
)


class TestPayoffMatrix:
    """支付矩阵构建测试"""

    def test_build_payoff_matrix_basic(self):
        """测试基本支付矩阵构建"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2),
            Employee("李四", Position.DOCTOR, 8, 1.5),
        ]
        bonus_total = 10000.0

        row_payoff, col_payoff = build_payoff_matrix(members, bonus_total)

        assert row_payoff.shape == (2, 2)
        assert col_payoff.shape == (2, 2)

        # 对角线应该为 0
        assert row_payoff[0, 0] == 0
        assert row_payoff[1, 1] == 0

        # 非对角线应该为贡献比例 * 奖金总额
        total_contrib = 1.2 + 1.5
        assert row_payoff[0, 1] == pytest.approx((1.2 / total_contrib) * bonus_total)
        assert row_payoff[1, 0] == pytest.approx((1.5 / total_contrib) * bonus_total)

    def test_build_payoff_matrix_three_players(self):
        """测试三人支付矩阵"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
            Employee("C", Position.TECHNICIAN, 2, 0.8),
        ]
        bonus_total = 15000.0

        row_payoff, col_payoff = build_payoff_matrix(members, bonus_total)

        assert row_payoff.shape == (3, 3)
        assert col_payoff.shape == (3, 3)

    def test_build_payoff_matrix_invalid(self):
        """测试无效输入"""
        members = [Employee("A", Position.NURSE, 3, 1.0)]

        with pytest.raises(ValueError):
            build_payoff_matrix(members, 10000.0)


class TestNashEquilibrium:
    """纳什均衡计算测试"""

    def test_nash_equilibrium_two_player(self):
        """测试双人博弈纳什均衡"""
        # 简单的支付矩阵
        row_payoff = np.array([[3, 0], [0, 2]])
        col_payoff = np.array([[2, 1], [0, 3]])

        eq = nash_equilibrium((row_payoff, col_payoff))

        assert eq is not None
        assert len(eq[0]) == 2
        assert len(eq[1]) == 2
        # 策略和应为 1
        assert np.isclose(sum(eq[0]), 1.0)
        assert np.isclose(sum(eq[1]), 1.0)

    def test_sequential_nash_solver(self):
        """测试顺序求解器"""
        row_payoff = np.array([[3, 0], [0, 2]])
        col_payoff = np.array([[2, 1], [0, 3]])

        eq = sequential_nash_solver(row_payoff, col_payoff, epsilon=0.001, max_iterations=500)

        assert eq is not None
        assert len(eq[0]) == 2
        assert len(eq[1]) == 2


class TestBestResponse:
    """最佳响应测试"""

    def test_best_response(self):
        """测试最佳响应计算"""
        payoff = np.array([[3, 0], [0, 2]])
        opponent_strategy = np.array([0.5, 0.5])

        br = best_response(payoff, opponent_strategy)

        # 应该选择期望收益更高的行动
        expected_payoffs = payoff @ opponent_strategy
        max_payoff = np.max(expected_payoffs)
        best_actions = (expected_payoffs >= max_payoff - 1e-10).astype(float)
        best_actions = best_actions / np.sum(best_actions)

        assert np.allclose(br, best_actions)


class TestStableDistribution:
    """稳定分配测试"""

    def test_find_stable_distribution(self):
        """测试稳定分配计算"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2),
            Employee("李四", Position.DOCTOR, 8, 1.5),
            Employee("王五", Position.NURSE, 3, 1.0),
        ]
        bonus_total = 10000.0

        # 初始均衡策略
        eq = (np.array([0.4, 0.4, 0.2]), np.array([0.3, 0.5, 0.2]))

        distribution = find_stable_distribution(eq, members, bonus_total)

        assert len(distribution) == 3
        assert "张三" in distribution
        assert "李四" in distribution
        assert "王五" in distribution

        # 分配总和应接近奖金总额
        total_distributed = sum(distribution.values())
        assert np.isclose(total_distributed, bonus_total, rtol=0.01)

        # 所有分配应为正数
        for amount in distribution.values():
            assert amount >= 0


class TestShapleyAllocation:
    """夏普利值分配测试"""

    def test_compute_shapley_allocation(self):
        """测试夏普利值计算"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
            Employee("C", Position.TECHNICIAN, 2, 0.8),
        ]
        bonus_total = 10000.0

        allocation = compute_shapley_allocation(members, bonus_total)

        assert len(allocation) == 3
        assert "A" in allocation
        assert "B" in allocation
        assert "C" in allocation

        # 分配总和应等于奖金总额
        total_allocated = sum(allocation.values())
        assert np.isclose(total_allocated, bonus_total, rtol=0.01)

        # 所有分配应为正数
        for amount in allocation.values():
            assert amount > 0

    def test_shapley_fairness(self):
        """测试夏普利分配的公平性"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 2.0),  # B 贡献更高
        ]
        bonus_total = 10000.0

        allocation = compute_shapley_allocation(members, bonus_total)

        # 贡献更高的 B 应该获得更多
        assert allocation["B"] > allocation["A"]


class TestMixedEquilibrium:
    """混合策略均衡测试"""

    def test_compute_mixed_equilibrium_two_players(self):
        """测试双人混合均衡"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
        ]
        bonus_total = 10000.0

        result = compute_mixed_equilibrium(members, bonus_total)

        assert result is not None
        assert isinstance(result, GameResult)
        assert len(result.distribution) == 2
        assert np.isclose(sum(result.distribution.values()), bonus_total, rtol=0.01)

    def test_compute_mixed_equilibrium_multiple_players(self):
        """测试多人混合均衡"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
            Employee("C", Position.NURSE, 2, 0.8),
            Employee("D", Position.TECHNICIAN, 4, 1.2),
        ]
        bonus_total = 20000.0

        result = compute_mixed_equilibrium(members, bonus_total)

        assert result is not None
        assert len(result.distribution) == 4


class TestStabilityAnalysis:
    """稳定性分析测试"""

    def test_analyze_game_stability_stable(self):
        """测试稳定方案识别"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
        ]
        bonus_total = 10000.0

        # 接近 Shapley 值的分配（应该稳定）
        total_contrib = 1.0 + 1.5
        allocation = {
            "A": (1.0 / total_contrib) * bonus_total * 1.05,  # 5% 偏差
            "B": (1.5 / total_contrib) * bonus_total * 0.97,  # -3% 偏差
        }

        stability = analyze_game_stability(allocation, members, bonus_total)

        assert "is_stable" in stability
        assert "stability_score" in stability
        assert stability["stability_score"] > 70

    def test_analyze_game_stability_unstable(self):
        """测试不稳定方案识别"""
        members = [
            Employee("A", Position.NURSE, 3, 1.0),
            Employee("B", Position.DOCTOR, 5, 1.5),
        ]
        bonus_total = 10000.0

        # 偏差较大的分配（应该不稳定）
        allocation = {
            "A": bonus_total * 0.8,  # 80%
            "B": bonus_total * 0.2,  # 20%
        }

        stability = analyze_game_stability(allocation, members, bonus_total)

        # 不稳定方案的最大偏差应该较大
        assert stability["max_deviation"] > 0.2 or not stability["is_stable"]


class TestFactorial:
    """阶乘函数测试"""

    def test_factorial_basic(self):
        """测试基本阶乘"""
        assert factorial(0) == 1.0
        assert factorial(1) == 1.0
        assert factorial(2) == 2.0
        assert factorial(3) == 6.0
        assert factorial(5) == 120.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
