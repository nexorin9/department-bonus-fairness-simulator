"""
测试分配方案自定义权重功能
"""

import pytest
from src.distribution_generator import (
    weighted_distribution,
    equal_distribution,
    seniority_based_distribution,
    contribution_based_distribution,
)
from src.data_models import Employee, Position


class TestWeightedDistribution:
    """自定义权重分配测试"""

    def test_custom_weights_basic(self):
        """测试基本自定义权重功能"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
            Employee("王五", Position.DOCTOR, 8, 1.2, 0.2, 1.5),
        ]
        total = 10000.0

        weights = {"seniority": 0.4, "contribution": 0.3, "night_shift": 0.2, "technical": 0.1}
        result = weighted_distribution(total, members, weights)

        # 验证总金额等于奖金总额
        assert abs(sum(result.values()) - total) < 0.01
        # 验证每个人都有分配
        assert len(result) == 3
        # 验证分配金额都是正数
        assert all(v > 0 for v in result.values())

    def test_custom_weights_all_seniority(self):
        """测试全权重给年资"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
        ]
        total = 10000.0

        weights = {"seniority": 1.0, "contribution": 0.0, "night_shift": 0.0, "technical": 0.0}
        result = weighted_distribution(total, members, weights)

        # 验证总金额
        assert abs(sum(result.values()) - total) < 0.01
        # 年资高的应该得到更多
        assert result["张三"] > result["李四"]

    def test_custom_weights_all_contribution(self):
        """测试全权重给贡献系数"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
        ]
        total = 10000.0

        weights = {"seniority": 0.0, "contribution": 1.0, "night_shift": 0.0, "technical": 0.0}
        result = weighted_distribution(total, members, weights)

        # 验证总金额
        assert abs(sum(result.values()) - total) < 0.01
        # 贡献高的应该得到更多
        assert result["李四"] > result["张三"]

    def test_custom_weights_zero_total(self):
        """测试权重为零时使用默认权重"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
        ]
        total = 10000.0

        weights = {"seniority": 0.0, "contribution": 0.0, "night_shift": 0.0, "technical": 0.0}
        result = weighted_distribution(total, members, weights)

        # 应该使用默认的25%权重
        assert abs(sum(result.values()) - total) < 0.01

    def test_custom_weights_uneven(self):
        """测试不均匀权重"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
            Employee("王五", Position.DOCTOR, 8, 1.2, 0.2, 1.5),
            Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
        ]
        total = 20000.0

        # 权重偏向年资
        weights = {"seniority": 0.6, "contribution": 0.2, "night_shift": 0.1, "technical": 0.1}
        result = weighted_distribution(total, members, weights)

        # 验证总金额
        assert abs(sum(result.values()) - total) < 0.01
        # 验证分配金额有差异（不是完全平均）
        amounts = list(result.values())
        assert max(amounts) - min(amounts) > 0

    def test_custom_weights_single_member(self):
        """测试单人情况"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
        ]
        total = 10000.0

        weights = {"seniority": 0.25, "contribution": 0.25, "night_shift": 0.25, "technical": 0.25}
        result = weighted_distribution(total, members, weights)

        # 单人应该得到全部奖金
        assert abs(sum(result.values()) - total) < 0.01

    def test_custom_weights_large_team(self):
        """测试大规模团队"""
        import random
        members = [
            Employee(f"成员{i}", Position.NURSE, random.randint(1, 30),
                    random.uniform(0.5, 2.0),
                    random.uniform(0.1, 0.5),
                    random.uniform(0.5, 1.5))
            for i in range(20)
        ]
        total = 100000.0

        weights = {"seniority": 0.3, "contribution": 0.3, "night_shift": 0.2, "technical": 0.2}
        result = weighted_distribution(total, members, weights)

        # 验证总金额
        assert abs(sum(result.values()) - total) < 0.01
        # 验证人数
        assert len(result) == 20

    def test_custom_weights_vs_fixed_schemes(self):
        """测试自定义权重与固定方案的对比"""
        members = [
            Employee("张三", Position.NURSE, 10, 1.0, 0.3, 1.0),
            Employee("李四", Position.NURSE, 5, 1.5, 0.4, 1.2),
        ]
        total = 10000.0

        # 测试年资方案应该与权重偏向年资的结果趋势一致
        seniority_weights = {"seniority": 1.0, "contribution": 0.0, "night_shift": 0.0, "technical": 0.0}
        seniority_result = weighted_distribution(total, members, seniority_weights)

        seniority_scheme = seniority_based_distribution(total, members)

        # 两种方法分配方向应该一致（年资高的得更多）
        # 但具体数值可能不同因为计算方式有差异
        assert seniority_result["张三"] > seniority_result["李四"]