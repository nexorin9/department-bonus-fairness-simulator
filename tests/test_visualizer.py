"""
可视化模块测试
"""

import pytest
import os
import sys
import tempfile

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from visualizer import (
    plot_lorenz_curve,
    plot_scheme_comparison,
    plot_complaint_risk,
    plot_fairness_score_comparison,
    generate_all_charts,
)


class TestVisualizer:
    """可视化模块测试类"""

    def test_plot_lorenz_curve(self, tmp_path):
        """测试洛伦兹曲线绘制"""
        lorenz_data = {
            "方案A": ([0, 0.25, 0.5, 0.75, 1.0], [0, 0.2, 0.4, 0.7, 1.0]),
            "方案B": ([0, 0.25, 0.5, 0.75, 1.0], [0, 0.3, 0.55, 0.8, 1.0]),
        }
        output_path = str(tmp_path / "lorenz.png")
        result = plot_lorenz_curve(lorenz_data, output_path)
        assert os.path.exists(result)
        assert result == output_path

    def test_plot_scheme_comparison(self, tmp_path):
        """测试方案对比图绘制"""
        schemes = ["平均分配", "年资系数", "贡献系数"]
        gini = [0.05, 0.25, 0.35]
        equality = [95, 70, 60]
        output_path = str(tmp_path / "comparison.png")
        result = plot_scheme_comparison(schemes, gini, equality, output_path)
        assert os.path.exists(result)
        assert result == output_path

    def test_plot_complaint_risk(self, tmp_path):
        """测试抱怨风险图绘制"""
        members = ["张三", "李四", "王五", "赵六"]
        risks = [85, 55, 30, 15]
        output_path = str(tmp_path / "risk.png")
        result = plot_complaint_risk(members, risks, output_path)
        assert os.path.exists(result)
        assert result == output_path

    def test_plot_fairness_score_comparison(self, tmp_path):
        """测试公平感评分对比图绘制"""
        schemes = ["平均分配", "年资系数", "贡献系数"]
        scores = [95, 75, 60]
        output_path = str(tmp_path / "fairness.png")
        result = plot_fairness_score_comparison(schemes, scores, output_path)
        assert os.path.exists(result)
        assert result == output_path

    def test_plot_with_empty_data(self, tmp_path):
        """测试空数据情况"""
        output_path = str(tmp_path / "empty.png")
        # 空数据应该能正常处理，不抛出异常
        lorenz_data = {}
        result = plot_lorenz_curve(lorenz_data, output_path)
        # 空数据会创建空白图
        assert os.path.exists(result) or result is None

    def test_chart_file_format(self, tmp_path):
        """测试图表文件格式"""
        schemes = ["平均分配", "年资系数"]
        gini = [0.05, 0.25]
        equality = [95, 70]
        output_path = str(tmp_path / "test.png")
        plot_scheme_comparison(schemes, gini, equality, output_path)

        # 验证文件格式
        assert output_path.endswith('.png')
        assert os.path.getsize(output_path) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])