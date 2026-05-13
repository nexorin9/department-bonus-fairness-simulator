"""
HTML 报告生成器

将分析结果渲染为 HTML 报告，支持嵌入 ECharts 图表。
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .analyzer import AnalysisResult


def generate_charts_data(result: AnalysisResult) -> Dict[str, Any]:
    """
    生成 ECharts 图表配置数据

    Args:
        result: 分析结果

    Returns:
        包含所有图表配置数据的字典
    """
    scheme_metrics = result.scheme_metrics
    scheme_names = list(scheme_metrics.keys())

    # 方案对比数据
    gini_data = [scheme_metrics[name]["gini"] for name in scheme_names]
    equality_data = [scheme_metrics[name]["equality"] for name in scheme_names]
    equity_data = [scheme_metrics[name]["equity"] for name in scheme_names]
    fairness_data = [scheme_metrics[name]["fairness_score"] for name in scheme_names]

    # 基尼系数对比数据
    gini_comparison = [
        {"name": name, "value": scheme_metrics[name]["gini"]}
        for name in scheme_names
    ]

    # 最优方案分配数据
    best_scheme = result.best_scheme
    distribution = result.schemes.get(best_scheme, {})
    distribution_data = [
        {"name": name, "value": value}
        for name, value in distribution.items()
    ]

    # 抱怨风险数据
    risk_data = [
        {
            "member_name": risk["member_name"],
            "risk_score": risk["risk_score"],
            "expected": risk["expected"],
            "actual": risk["actual"],
            "risk_level": risk["risk_level"],
        }
        for risk in result.risk_assessments
    ]

    return {
        "scheme_metrics": scheme_metrics,
        "scheme_names": scheme_names,
        "gini_data": gini_data,
        "equality_data": equality_data,
        "equity_data": equity_data,
        "fairness_data": fairness_data,
        "gini_comparison": gini_comparison,
        "distribution_data": distribution_data,
        "risk_data": risk_data,
        "best_scheme": best_scheme,
    }


def prepare_template_context(result: AnalysisResult) -> Dict[str, Any]:
    """
    准备 Jinja2 模板上下文数据

    Args:
        result: 分析结果

    Returns:
        模板上下文字典
    """
    charts_data = generate_charts_data(result)

    # 提取成员姓名列表
    member_names = [m.name for m in result.department.members]

    # 方案名称列表
    scheme_names = charts_data["scheme_names"]

    # 排名方案列表 - 转换为 Jinja2 兼容格式
    ranked_schemes = [
        {"index": i, "name": name, "score": score}
        for i, (name, score) in enumerate(result.ranked_schemes)
    ]

    # 推荐建议
    recommendation = {
        "reasons": [],
        "warnings": [],
    }
    if result.best_scheme in result.scheme_metrics:
        metrics = result.scheme_metrics[result.best_scheme]
        gini = metrics["gini"]
        equality = metrics["equality"]

        if gini < 0.2:
            recommendation["reasons"].append(f"基尼系数较低（{gini:.2f}），分配较为平等")
        elif gini > 0.4:
            recommendation["reasons"].append(f"基尼系数较高（{gini:.2f}），存在分配不均")

        if equality > 80:
            recommendation["reasons"].append(f"平等度评分高（{equality:.1f}分），差异较小")

    if result.high_risk_count > 0:
        recommendation["warnings"].append(
            f"有 {result.high_risk_count} 位成员抱怨风险较高，需关注"
        )

    # 转换风险评估为列表格式（risk_assessments 是 TypedDict 列表）
    risk_assessments = list(result.risk_assessments)

    # 转换方案指标为可 JSON 序列化的格式
    scheme_metrics_serializable = {}
    for name, metrics in result.scheme_metrics.items():
        scheme_metrics_serializable[name] = dict(metrics)

    # 转换分配方案为可 JSON 序列化的格式
    schemes_serializable = {}
    for name, distribution in result.schemes.items():
        schemes_serializable[name] = distribution

    return {
        "generation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "department_name": result.department.name,
        "bonus_total": result.department.bonus_total,
        "member_count": result.department.member_count,
        "scheme_count": len(scheme_names),
        "best_scheme": result.best_scheme,
        "scheme_metrics": scheme_metrics_serializable,
        "schemes": schemes_serializable,
        "scheme_names": scheme_names,
        "member_names": member_names,
        "ranked_schemes": ranked_schemes,
        "recommendation": recommendation,
        "risk_assessments": risk_assessments,
        "high_risk_count": result.high_risk_count,
        # JSON 数据用于 ECharts
        "scheme_metrics_json": json.dumps(scheme_metrics_serializable, ensure_ascii=False),
        "schemes_json": json.dumps(schemes_serializable, ensure_ascii=False),
        "scheme_names_json": json.dumps(scheme_names, ensure_ascii=False),
        "member_names_json": json.dumps(member_names, ensure_ascii=False),
        "risk_assessments_json": json.dumps(risk_assessments, ensure_ascii=False),
    }


def floatformat_filter(value: float, arg: int = 1) -> str:
    """
    Django floatformat 模拟过滤器

    Args:
        value: 数值
        arg: 精度参数

    Returns:
        格式化后的字符串
    """
    if arg == 0:
        return str(int(round(value)))
    return f"{value:.{arg}f}"


def render_html_report(
    result: AnalysisResult,
    template_path: Optional[str] = None
) -> str:
    """
    将分析结果渲染为 HTML 报告

    Args:
        result: 分析结果
        template_path: 模板文件路径，若为 None 则使用默认模板

    Returns:
        渲染后的 HTML 字符串
    """
    if template_path is None:
        # 使用默认模板路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        template_dir = os.path.join(
            os.path.dirname(current_dir),
            "templates"
        )
        template_path = os.path.join(template_dir, "report_template.html")

    # 设置 Jinja2 环境
    env = Environment(
        loader=FileSystemLoader(os.path.dirname(template_path)),
        autoescape=select_autoescape(['html', 'xml'])
    )

    # 添加 enumerate 过滤器
    env.filters['enumerate'] = enumerate
    # 添加 floatformat 过滤器（Django 兼容）
    env.filters['floatformat'] = floatformat_filter

    # 加载模板
    template = env.get_template(os.path.basename(template_path))

    # 准备上下文
    context = prepare_template_context(result)

    # 渲染
    html = template.render(**context)

    return html


def save_report(html: str, output_path: str) -> None:
    """
    保存 HTML 报告到文件

    Args:
        html: HTML 内容
        output_path: 输出文件路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def generate_report(
    result: AnalysisResult,
    output_path: str,
    template_path: Optional[str] = None
) -> str:
    """
    生成完整报告并保存

    Args:
        result: 分析结果
        output_path: 输出文件路径
        template_path: 模板文件路径

    Returns:
        输出文件路径
    """
    html = render_html_report(result, template_path)
    save_report(html, output_path)
    return output_path


if __name__ == "__main__":
    # 简单测试
    print("=== HTML 报告生成器测试 ===")

    from analyzer import AnalysisResult, Department, Employee, Position
    from data_models import Department, Employee, Position

    # 创建测试数据
    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
    ]

    dept = Department(
        name="内科",
        bonus_total=10000.0,
        members=members
    )

    from analyzer import analyze_department

    result = analyze_department(dept)

    # 生成报告
    html = render_html_report(result)
    print(f"生成的 HTML 长度: {len(html)} 字符")

    # 保存到临时文件测试
    output_path = "data/test_report.html"
    save_report(html, output_path)
    print(f"报告已保存到: {output_path}")

    print("\n=== 测试完成 ===")