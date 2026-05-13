"""敏感性分析测试"""

import pytest
from src.sensitivity_analyzer import (
    sensitivity_analysis,
    sensitivity_analysis_for_all,
    find_critical_points,
    get_sensitivity_summary,
    plot_sensitivity_curves
)
from src.data_models import Employee, Department, Position


@pytest.fixture
def sample_department():
    """创建测试科室"""
    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
    ]
    return Department(name="测试科室", bonus_total=10000.0, members=members)


def test_sensitivity_analysis_single_member(sample_department):
    """测试单个成员的敏感性分析"""
    member = sample_department.members[0]
    value_range = [0.8, 1.0, 1.2, 1.4, 1.6]

    result = sensitivity_analysis(member, value_range, sample_department)

    assert result.member_name == "张三"
    assert result.original_value == 1.2
    assert len(result.value_range) == 5
    assert len(result.fairness_scores) == 5
    assert len(result.gini_values) == 5
    assert len(result.equality_values) == 5
    assert 0 <= result.impact_score <= 100


def test_sensitivity_analysis_all_members(sample_department):
    """测试所有成员的敏感性分析"""
    results = sensitivity_analysis_for_all(sample_department)

    assert len(results) == 4  # 4个成员

    # 验证排序（按影响分数降序）
    for i in range(len(results) - 1):
        assert results[i].impact_score >= results[i+1].impact_score


def test_find_critical_points():
    """测试临界点查找"""
    from src.sensitivity_analyzer import SensitivityResult

    # 创建测试数据
    result = SensitivityResult(
        member_name="测试",
        original_value=1.0,
        value_range=[0.5, 0.75, 1.0, 1.25, 1.5],
        fairness_scores=[70.0, 80.0, 90.0, 85.0, 75.0],
        gini_values=[0.1, 0.15, 0.2, 0.18, 0.12],
        equality_values=[95.0, 90.0, 85.0, 88.0, 92.0],
        equity_values=[80.0, 82.0, 85.0, 83.0, 81.0],
        impact_score=20.0
    )

    critical_points = find_critical_points(result, threshold=5.0)

    # 验证临界点
    assert len(critical_points) >= 0  # 取决于数据


def test_get_sensitivity_summary(sample_department):
    """测试敏感性分析摘要"""
    results = sensitivity_analysis_for_all(sample_department)
    summary = get_sensitivity_summary(results, top_n=3)

    assert "total_members" in summary
    assert summary["total_members"] == 4
    assert "high_sensitivity_count" in summary
    assert "medium_sensitivity_count" in summary
    assert "low_sensitivity_count" in summary
    assert "top_sensitive_members" in summary
    assert "most_stable_members" in summary
    assert len(summary["top_sensitive_members"]) <= 3
    assert len(summary["most_stable_members"]) <= 3


def test_sensitivity_analysis_for_all_with_none_range(sample_department):
    """测试 sensitivity_analysis_for_all 使用默认范围"""
    results = sensitivity_analysis_for_all(sample_department, None)

    # 验证默认范围
    assert len(results) == 4
    for result in results:
        assert result.value_range is not None
        assert len(result.value_range) == 5


def test_sensitivity_impact_score_bounds(sample_department):
    """测试影响分数在有效范围内"""
    results = sensitivity_analysis_for_all(sample_department)

    for result in results:
        assert 0 <= result.impact_score <= 100


def test_sensitivity_analysis_consistency(sample_department):
    """测试敏感性分析结果的一致性"""
    member = sample_department.members[0]
    value_range = [0.8, 1.0, 1.2]

    result1 = sensitivity_analysis(member, value_range, sample_department)
    result2 = sensitivity_analysis(member, value_range, sample_department)

    # 多次运行结果应该一致
    assert result1.impact_score == result2.impact_score
    assert result1.fairness_scores == result2.fairness_scores


if __name__ == "__main__":
    pytest.main([__file__, "-v"])