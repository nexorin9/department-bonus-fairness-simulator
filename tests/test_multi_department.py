"""
多科室对比功能测试
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_models import Employee, Department, Position
from src.analyzer import (
    analyze_multiple_departments,
    cross_department_comparison,
    analyze_department,
)


def create_test_department(name, member_count, bonus_total):
    """创建测试科室"""
    positions = [Position.NURSE, Position.DOCTOR, Position.TECHNICIAN]
    members = []
    for i in range(member_count):
        member = Employee(
            name=f"{name}成员{i+1}",
            position=positions[i % len(positions)],
            seniority=5 + i,
            contribution_score=1.0 + (i % 3) * 0.3,
            night_shift_ratio=0.2 + (i % 4) * 0.1,
            technical_difficulty=1.0 + (i % 3) * 0.2,
        )
        members.append(member)

    return Department(
        name=name,
        bonus_total=bonus_total,
        members=members
    )


class TestMultiDepartmentAnalysis:
    """多科室分析测试"""

    def test_analyze_multiple_departments(self):
        """测试多科室分析"""
        dept1 = create_test_department("内科", 5, 10000.0)
        dept2 = create_test_department("外科", 8, 15000.0)

        results = analyze_multiple_departments([dept1, dept2])

        assert len(results) == 2
        assert "内科" in results
        assert "外科" in results
        assert results["内科"]["member_count"] == 5
        assert results["外科"]["member_count"] == 8

    def test_cross_department_comparison(self):
        """测试横向对比"""
        dept1 = create_test_department("内科", 5, 10000.0)
        dept2 = create_test_department("外科", 8, 15000.0)

        comparison = cross_department_comparison([dept1, dept2])

        # 验证返回结构
        assert "departments" in comparison
        assert "scheme_names" in comparison
        assert "gini_matrix" in comparison
        assert "equality_matrix" in comparison
        assert "best_schemes" in comparison
        assert "overall_best" in comparison

        # 验证科室数量
        assert len(comparison["departments"]) == 2

        # 验证方案名称
        assert len(comparison["scheme_names"]) >= 6  # 至少6个标准方案

    def test_cross_department_with_specific_schemes(self):
        """测试指定方案的横向对比"""
        dept1 = create_test_department("内科", 4, 8000.0)
        dept2 = create_test_department("外科", 6, 12000.0)

        scheme_names = ["平均分配", "年资系数", "贡献系数"]
        comparison = cross_department_comparison([dept1, dept2], scheme_names)

        assert comparison["scheme_names"] == sorted(scheme_names)

    def test_cross_department_average_metrics(self):
        """测试平均指标计算"""
        dept1 = create_test_department("测试科1", 3, 5000.0)
        dept2 = create_test_department("测试科2", 4, 8000.0)

        comparison = cross_department_comparison([dept1, dept2])

        # 验证平均指标存在
        assert "average_gini" in comparison
        assert "average_equality" in comparison
        assert "average_equity" in comparison

        # 验证每个方案都有平均指标
        for scheme_name in comparison["scheme_names"]:
            assert scheme_name in comparison["average_gini"]
            assert scheme_name in comparison["average_equality"]

    def test_overall_best_schemes(self):
        """测试综合最优方案"""
        dept1 = create_test_department("测试科A", 4, 8000.0)
        dept2 = create_test_department("测试科B", 6, 12000.0)

        comparison = cross_department_comparison([dept1, dept2])
        overall_best = comparison["overall_best"]

        # 验证结构
        assert "gini" in overall_best
        assert "equality" in overall_best
        assert "equity" in overall_best
        assert "fairness" in overall_best

        # 验证每个指标都有最优方案
        for metric in ["gini", "equality", "equity", "fairness"]:
            assert "scheme" in overall_best[metric]
            assert "value" in overall_best[metric]


class TestSingleDepartmentAnalysis:
    """单科室分析（确保不破坏原有功能）"""

    def test_analyze_department_basic(self):
        """基本分析功能测试"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
            Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        ]
        dept = Department(name="测试科", bonus_total=10000.0, members=members)

        result = analyze_department(dept)

        assert result.department.name == "测试科"
        assert result.best_scheme is not None
        assert len(result.scheme_metrics) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])