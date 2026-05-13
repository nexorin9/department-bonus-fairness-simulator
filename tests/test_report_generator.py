"""
单元测试：HTML 报告生成器
"""

import os
import json
import tempfile
import pytest

from src.data_models import Employee, Department, Position
from src.analyzer import analyze_department
from src.report_generator import (
    generate_charts_data,
    prepare_template_context,
    render_html_report,
    save_report,
    generate_report,
)


@pytest.fixture
def sample_department():
    """创建测试用科室数据"""
    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
    ]
    return Department(
        name="内科",
        bonus_total=10000.0,
        members=members
    )


@pytest.fixture
def sample_result(sample_department):
    """创建测试用分析结果"""
    return analyze_department(sample_department)


class TestGenerateChartsData:
    """测试图表数据生成"""

    def test_returns_dict(self, sample_result):
        """返回类型应为字典"""
        data = generate_charts_data(sample_result)
        assert isinstance(data, dict)

    def test_contains_required_keys(self, sample_result):
        """应包含所有必需的键"""
        data = generate_charts_data(sample_result)
        required_keys = [
            "scheme_metrics", "scheme_names", "gini_data", "equality_data",
            "equity_data", "fairness_data", "gini_comparison",
            "distribution_data", "risk_data", "best_scheme"
        ]
        for key in required_keys:
            assert key in data, f"缺少键: {key}"

    def test_scheme_names_match_metrics(self, sample_result):
        """方案名称列表应与指标键一致"""
        data = generate_charts_data(sample_result)
        assert data["scheme_names"] == list(data["scheme_metrics"].keys())

    def test_risk_data_structure(self, sample_result):
        """风险数据结构验证"""
        data = generate_charts_data(sample_result)
        for risk in data["risk_data"]:
            assert "member_name" in risk
            assert "risk_score" in risk
            assert "expected" in risk
            assert "actual" in risk
            assert "risk_level" in risk


class TestPrepareTemplateContext:
    """测试模板上下文准备"""

    def test_returns_dict(self, sample_result):
        """返回类型应为字典"""
        context = prepare_template_context(sample_result)
        assert isinstance(context, dict)

    def test_contains_basic_info(self, sample_result):
        """应包含基本信息"""
        context = prepare_template_context(sample_result)
        assert "generation_time" in context
        assert "department_name" in context
        assert "bonus_total" in context
        assert context["department_name"] == "内科"
        assert context["bonus_total"] == 10000.0

    def test_contains_recommendation(self, sample_result):
        """应包含推荐建议"""
        context = prepare_template_context(sample_result)
        assert "recommendation" in context
        assert "reasons" in context["recommendation"]
        assert "warnings" in context["recommendation"]

    def test_scheme_metrics_serializable(self, sample_result):
        """方案指标应可 JSON 序列化"""
        context = prepare_template_context(sample_result)
        # 验证 JSON 序列化不报错
        json_str = context["scheme_metrics_json"]
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_member_names_match_department(self, sample_result):
        """成员姓名应与科室一致"""
        context = prepare_template_context(sample_result)
        expected_names = [m.name for m in sample_result.department.members]
        assert context["member_names"] == expected_names


class TestRenderHtmlReport:
    """测试 HTML 渲染"""

    def test_returns_string(self, sample_result):
        """应返回字符串"""
        html = render_html_report(sample_result)
        assert isinstance(html, str)

    def test_contains_department_name(self, sample_result):
        """HTML 应包含科室名称"""
        html = render_html_report(sample_result)
        assert "内科" in html

    def test_contains_bonus_total(self, sample_result):
        """HTML 应包含奖金总额"""
        html = render_html_report(sample_result)
        assert "10000" in html

    def test_contains_scheme_comparison(self, sample_result):
        """HTML 应包含方案对比"""
        html = render_html_report(sample_result)
        assert "方案对比" in html

    def test_contains_recommendation(self, sample_result):
        """HTML 应包含推荐方案"""
        html = render_html_report(sample_result)
        assert "推荐方案" in html or "best_scheme" in html.lower()

    def test_contains_chart_divs(self, sample_result):
        """HTML 应包含图表容器"""
        html = render_html_report(sample_result)
        assert "scheme-comparison-chart" in html
        assert "gini-comparison-chart" in html
        assert "distribution-chart" in html
        assert "risk-chart" in html

    def test_echarts_initialized(self, sample_result):
        """HTML 应初始化 ECharts"""
        html = render_html_report(sample_result)
        assert "echarts.init" in html


class TestSaveReport:
    """测试报告保存"""

    def test_creates_directory(self, sample_result):
        """应创建目录"""
        html = render_html_report(sample_result)
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            temp_path = f.name
        os.unlink(temp_path)

        output_path = os.path.join(
            os.path.dirname(temp_path),
            "subdir",
            "report.html"
        )
        save_report(html, output_path)
        assert os.path.exists(output_path)
        os.unlink(output_path)
        os.rmdir(os.path.dirname(output_path))

    def test_saves_correct_content(self, sample_result):
        """应保存正确内容"""
        html = render_html_report(sample_result)
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            temp_path = f.name
        try:
            save_report(html, temp_path)
            with open(temp_path, "r", encoding="utf-8") as f:
                saved_content = f.read()
            assert saved_content == html
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestGenerateReport:
    """测试完整报告生成"""

    def test_returns_output_path(self, sample_result):
        """应返回输出路径"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.html")
            result = generate_report(sample_result, output_path)
            assert result == output_path

    def test_file_exists(self, sample_result):
        """文件应存在"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.html")
            generate_report(sample_result, output_path)
            assert os.path.exists(output_path)

    def test_file_has_content(self, sample_result):
        """文件应有内容"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.html")
            generate_report(sample_result, output_path)
            with open(output_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert len(content) > 0
            assert "内科" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])