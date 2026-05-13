"""
抱怨率预测模型测试
"""

import pytest
from src.satisfaction_predictor import (
    predict_satisfaction,
    complaint_risk_score,
    high_risk_members,
    generate_complaint_report,
    print_complaint_report
)
from src.data_models import Employee, Department, Position


class TestPredictSatisfaction:
    """测试满意度预测"""

    def test_actual_equals_expected(self):
        """实际等于期望时满意度高"""
        member = Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)
        sat = predict_satisfaction(member, 2000, 2000)
        assert sat >= 70.0

    def test_actual_less_than_expected(self):
        """实际少于期望时满意度下降"""
        member = Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)
        sat = predict_satisfaction(member, 1500, 2000)
        assert sat < 70.0

    def test_actual_greater_than_expected(self):
        """实际多于期望时有上限"""
        member = Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)
        sat = predict_satisfaction(member, 3000, 2000)
        assert sat <= 95.0

    def test_zero_expected_returns_50(self):
        """期望为零时返回中立值"""
        member = Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)
        sat = predict_satisfaction(member, 1000, 0)
        assert sat == 50.0


class TestComplaintRiskScore:
    """测试抱怨风险评分"""

    def test_low_risk_when_actual_equals_expected(self):
        """实际等于期望时低风险"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        ]
        actual = {"张三": 2000}
        expected = {"张三": 2000}
        risk = complaint_risk_score(members, "test", actual, expected)
        assert risk["张三"] < 30.0

    def test_high_risk_when_actual_less_expected(self):
        """实际少于期望时高风险"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        ]
        actual = {"张三": 1000}
        expected = {"张三": 2000}
        risk = complaint_risk_score(members, "test", actual, expected)
        assert risk["张三"] > 50.0

    def test_nurse_night_shift_adjustment(self):
        """护士夜班占比高的调整"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.0, 0.5, 1.0),  # 夜班50%
        ]
        actual = {"张三": 1500}
        expected = {"张三": 2000}
        risk = complaint_risk_score(members, "test", actual, expected)
        # 护士夜班高应该风险评分更高
        assert risk["张三"] > 50.0


class TestHighRiskMembers:
    """测试高风险成员识别"""

    def test_no_high_risk_below_threshold(self):
        """低于阈值时无高风险"""
        members = [Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)]
        risk_scores = {"张三": 50.0}
        high_risk = high_risk_members(members, risk_scores, threshold=60.0)
        assert len(high_risk) == 0

    def test_high_risk_above_threshold(self):
        """高于阈值时有高风险"""
        members = [Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0)]
        risk_scores = {"张三": 70.0}
        high_risk = high_risk_members(members, risk_scores, threshold=60.0)
        assert len(high_risk) == 1
        assert high_risk[0]["name"] == "张三"

    def test_high_risk_sorted_by_score(self):
        """高风险按评分降序排列"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
            Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        ]
        risk_scores = {"张三": 65.0, "李四": 80.0, "王五": 55.0}
        high_risk = high_risk_members(members, risk_scores, threshold=60.0)
        assert len(high_risk) == 2
        assert high_risk[0]["name"] == "李四"  # 80 > 65


class TestGenerateComplaintReport:
    """测试抱怨报告生成"""

    def test_report_generation(self):
        """报告生成正常"""
        members = [
            Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        ]
        dept = Department("测试科", 10000, members)
        actual = {"张三": 2000, "李四": 2500}
        expected = {"张三": 1800, "李四": 2200}
        risk = {"张三": 45.0, "李四": 55.0}

        report = generate_complaint_report(dept, "综合分配", actual, expected, risk)

        assert report["department_name"] == "测试科"
        assert report["scheme_name"] == "综合分配"
        assert report["total_members"] == 2
        assert "high_risk_members" in report
        assert "recommendation" in report

    def test_recommendation_for_high_risk(self):
        """高风险时建议重新评估"""
        members = [Employee("张三", Position.NURSE, 20, 0.8, 0.5, 1.0)]
        dept = Department("测试科", 10000, members)
        actual = {"张三": 1000}
        expected = {"张三": 5000}
        risk = {"张三": 85.0}

        report = generate_complaint_report(dept, "综合分配", actual, expected, risk)

        assert "重新评估" in report["recommendation"] or "调整" in report["recommendation"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])