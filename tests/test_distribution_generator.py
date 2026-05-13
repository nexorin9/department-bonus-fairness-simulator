"""
分配方案生成器单元测试
"""

import pytest
from src.data_models import Employee, Department, Position
from src.distribution_generator import (
    equal_distribution,
    seniority_based_distribution,
    contribution_based_distribution,
    weighted_distribution,
    mixed_distribution,
    compare_schemes,
    rank_schemes,
    generate_all_schemes,
)


class TestEqualDistribution:
    """平均分配测试"""

    def test_equal_distribution_basic(self):
        """测试基本平均分配"""
        members = [
            Employee("甲", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("乙", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("丙", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("丁", Position.NURSE, 1, 1.0, 0.0, 1.0),
        ]
        result = equal_distribution(10000.0, members)
        assert len(result) == 4
        assert all(abs(v - 2500.0) < 0.01 for v in result.values())

    def test_equal_distribution_single(self):
        """测试单人平均分配"""
        members = [
            Employee("甲", Position.NURSE, 1, 1.0, 0.0, 1.0),
        ]
        result = equal_distribution(5000.0, members)
        assert len(result) == 1
        assert list(result.values())[0] == 5000.0

    def test_equal_distribution_zero(self):
        """测试零分配"""
        members = [
            Employee("甲", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("乙", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("丙", Position.NURSE, 1, 1.0, 0.0, 1.0),
            Employee("丁", Position.NURSE, 1, 1.0, 0.0, 1.0),
        ]
        result = equal_distribution(0.0, members)
        assert len(result) == 4
        assert all(v == 0.0 for v in result.values())


class TestSeniorityBasedDistribution:
    """年资系数分配测试"""

    def test_seniority_basic(self):
        """测试基本年资分配"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.0, 0.0, 1.0),
            Employee("李四", Position.NURSE, 10, 1.0, 0.0, 1.0),
        ]
        result = seniority_based_distribution(10000.0, members)
        # 总年资 15，张三占 5/15，李四占 10/15
        assert abs(result["张三"] - 3333.33) < 0.01
        assert abs(result["李四"] - 6666.67) < 0.01

    def test_seniority_equal(self):
        """测试年资相同时退化为平均分配"""
        members = [
            Employee("甲", Position.NURSE, 5, 1.0, 0.0, 1.0),
            Employee("乙", Position.NURSE, 5, 1.0, 0.0, 1.0),
        ]
        result = seniority_based_distribution(10000.0, members)
        assert all(abs(v - 5000.0) < 0.01 for v in result.values())


class TestContributionBasedDistribution:
    """贡献系数分配测试"""

    def test_contribution_basic(self):
        """测试基本贡献分配"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.0, 0.0, 1.0),
            Employee("李四", Position.NURSE, 5, 2.0, 0.0, 1.0),
        ]
        result = contribution_based_distribution(9000.0, members)
        # 总贡献 3.0，张三占 1/3，李四占 2/3
        assert abs(result["张三"] - 3000.0) < 0.01
        assert abs(result["李四"] - 6000.0) < 0.01


class TestWeightedDistribution:
    """加权分配测试"""

    def test_weighted_basic(self):
        """测试基本加权分配"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.0, 0.0, 1.0),
            Employee("李四", Position.NURSE, 5, 1.0, 0.0, 1.0),
        ]
        weights = {"seniority": 0.5, "contribution": 0.5, "night_shift": 0.0, "technical": 0.0}
        result = weighted_distribution(10000.0, members, weights)
        assert len(result) == 2

    def test_weighted_zero_weights(self):
        """测试零权重时使用默认权重"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.0, 0.0, 1.0),
        ]
        weights = {"seniority": 0.0, "contribution": 0.0, "night_shift": 0.0, "technical": 0.0}
        result = weighted_distribution(10000.0, members, weights)
        assert len(result) == 1
        assert list(result.values())[0] == 10000.0


class TestCompareSchemes:
    """方案对比测试"""

    def test_compare_basic(self):
        """测试基本方案对比"""
        schemes = {
            "方案A": {"甲": 2500.0, "乙": 2500.0, "丙": 2500.0, "丁": 2500.0},
            "方案B": {"甲": 4000.0, "乙": 3000.0, "丙": 2000.0, "丁": 1000.0},
        }
        result = compare_schemes(schemes)

        # 方案A应该基尼系数为0
        assert result["方案A"]["gini"] == 0.0
        # 方案B应该有正基尼系数
        assert result["方案B"]["gini"] > 0.0

        # 方案A平等度应为100
        assert result["方案A"]["equality"] == 100.0


class TestRankSchemes:
    """方案排序测试"""

    def test_rank_equality(self):
        """测试按平等度排序"""
        comparison = {
            "方案A": {"gini": 0.0, "equality": 100.0, "equity": 100.0},
            "方案B": {"gini": 0.5, "equality": 60.0, "equity": 70.0},
            "方案C": {"gini": 0.3, "equality": 80.0, "equity": 85.0},
        }
        ranked = rank_schemes(comparison, "equality")
        # 应该是降序排列
        assert ranked[0] == ("方案A", 100.0)
        assert ranked[1] == ("方案C", 80.0)
        assert ranked[2] == ("方案B", 60.0)


class TestGenerateAllSchemes:
    """生成所有方案测试"""

    def test_generate_all(self):
        """测试生成所有标准方案"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        ]
        schemes = generate_all_schemes(10000.0, members)

        assert len(schemes) == 6  # 6种标准方案
        assert "平均分配" in schemes
        assert "年资系数" in schemes
        assert "贡献系数" in schemes
        assert "综合分配" in schemes
        assert "护理岗偏好" in schemes
        assert "医生岗偏好" in schemes

    def test_all_schemes_sum_to_total(self):
        """测试所有方案分配总额等于奖金总额"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        ]
        total = 10000.0
        schemes = generate_all_schemes(total, members)

        for name, dist in schemes.items():
            total_dist = sum(dist.values())
            assert abs(total_dist - total) < 0.01, f"{name} 分配总额不为 {total}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])