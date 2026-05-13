"""
主分析流程测试
"""

import pytest
import sys
sys.path.insert(0, '.')

from src.analyzer import analyze_department, generate_recommendations, AnalysisResult
from src.data_models import Employee, Department, Position


class TestAnalyzeDepartment:
    """测试 analyze_department 函数"""

    def test_basic_analysis(self):
        """基本分析流程测试"""
        members = [
            Employee('张三', Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee('李四', Position.NURSE, 8, 1.5, 0.4, 1.2),
            Employee('王五', Position.DOCTOR, 10, 1.8, 0.2, 1.5),
            Employee('赵六', Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
        ]

        dept = Department(name='测试科室', bonus_total=10000.0, members=members)
        result = analyze_department(dept)

        assert isinstance(result, AnalysisResult)
        assert result.best_scheme is not None
        assert len(result.schemes) > 0
        assert len(result.ranked_schemes) > 0
        assert result.high_risk_count >= 0
        print(f"Best scheme: {result.best_scheme}, High risk: {result.high_risk_count}")

    def test_ranked_schemes_order(self):
        """验证方案排名顺序（平等度高的在前）"""
        members = [
            Employee('成员A', Position.NURSE, 5, 1.0, 0.2, 1.0),
            Employee('成员B', Position.DOCTOR, 10, 1.5, 0.1, 1.5),
        ]

        dept = Department(name='测试', bonus_total=5000.0, members=members)
        result = analyze_department(dept)

        # 验证排名
        for i in range(len(result.ranked_schemes) - 1):
            _, score_i = result.ranked_schemes[i]
            _, score_j = result.ranked_schemes[i + 1]
            assert score_i >= score_j, "排名应按分数降序"

    def test_risk_assessments(self):
        """风险评估测试"""
        members = [
            Employee('张三', Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee('李四', Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        ]

        dept = Department(name='内科', bonus_total=8000.0, members=members)
        result = analyze_department(dept)

        assert len(result.risk_assessments) == len(members)
        for assessment in result.risk_assessments:
            # risk_assessments 是 TypedDict列表，访问用 dict[key] 方式
            assert assessment['member_name'] in [m.name for m in members]
            assert assessment['risk_level'] in ["high", "medium", "low"]

    def test_generate_recommendations(self):
        """推荐生成测试"""
        members = [
            Employee('张三', Position.NURSE, 5, 1.2, 0.3, 1.0),
            Employee('李四', Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        ]

        dept = Department(name='双人员科室', bonus_total=3000.0, members=members)
        result = analyze_department(dept)
        recs = generate_recommendations(result)

        assert "recommended_scheme" in recs
        assert "reason" in recs
        assert "metrics" in recs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])