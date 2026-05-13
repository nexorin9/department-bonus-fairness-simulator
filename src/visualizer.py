"""
可视化模块

使用 matplotlib 生成洛伦兹曲线、方案对比和抱怨风险图表。
"""

import os
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import rcParams

# 尝试设置中文字体
_fonts_loaded = False
_font_path = None

def _ensure_chinese_font():
    """确保中文字体可用"""
    global _fonts_loaded, _font_path
    if _fonts_loaded:
        return

    # 常见中文字体路径（Windows）
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",     # 黑体
        "C:/Windows/Fonts/simsun.ttc",     # 宋体
        "C:/Windows/Fonts/Microsoft YaHei UI.ttf",
        "C:/Windows/Fonts/STKAITI.TTF",    # 楷体
        "C:/Windows/Fonts/STZHONGS.TTF",  # 华文中宋
    ]

    for path in font_paths:
        if os.path.exists(path):
            _font_path = path
            try:
                fm.fontManager.addfont(path)
                font_prop = fm.FontProperties(fname=path)
                plt.rcParams['font.family'] = font_prop.get_name()
                plt.rcParams['axes.unicode_minus'] = False
                _fonts_loaded = True
                return
            except Exception:
                pass

    # 如果找不到中文字体，使用备选方案
    try:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei UI', 'SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        _fonts_loaded = True
    except Exception:
        pass


def plot_lorenz_curve(
    gini_data: Dict[str, Tuple[List[float], List[float]]],
    output_path: str
) -> str:
    """
    绘制洛伦兹曲线图

    Args:
        gini_data: 包含方案名称到洛伦兹曲线数据的字典
                   格式: {scheme_name: ([cumulative_population], [cumulative_income])}
        output_path: 输出文件路径

    Returns:
        保存的文件路径
    """
    _ensure_chinese_font()

    fig, ax = plt.subplots(figsize=(8, 8))

    # 绘制完全平等线
    ax.plot([0, 1], [0, 1], 'k--', label='完全平等线', linewidth=1.5)

    # 绘制各方案的洛伦兹曲线
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, (scheme_name, (cum_pop, cum_income)) in enumerate(gini_data.items()):
        color = colors[i % len(colors)]
        ax.plot(cum_pop, cum_income, label=scheme_name, linewidth=2, color=color)

        # 填充面积（基尼系数区域）
        ax.fill_between(
            cum_pop, cum_income,
            [x for x in range(len(cum_income))],
            alpha=0.1, color=color
        )

    ax.set_xlabel('累计人口比例', fontsize=12)
    ax.set_ylabel('累计收入比例', fontsize=12)
    ax.set_title('洛伦兹曲线对比', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # 添加基尼系数标注
    gini_text = "基尼系数:\n"
    for scheme_name, (cum_pop, cum_income) in gini_data.items():
        # 计算基尼系数 = 1 - 2 * 曲线下面积
        # 简化为近似计算
        arr = np.array(cum_income)
        n = len(arr)
        if n > 0:
            gini = 1 - 2 * np.trapz(cum_income, cum_pop)
            gini_text += f"{scheme_name}: {gini:.3f}\n"

    ax.text(0.05, 0.95, gini_text.strip(), transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_scheme_comparison(
    scheme_names: List[str],
    gini_values: List[float],
    equality_values: List[float],
    output_path: str
) -> str:
    """
    绘制方案对比柱状图

    Args:
        scheme_names: 方案名称列表
        gini_values: 各方案的基尼系数
        equality_values: 各方案的平等度评分
        output_path: 输出文件路径

    Returns:
        保存的文件路径
    """
    _ensure_chinese_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(scheme_names))
    width = 0.35

    # 基尼系数（越低越好，所以反转显示）
    bars1 = ax1.bar(x, gini_values, width, color='#d62728', alpha=0.8)
    ax1.set_xlabel('分配方案', fontsize=11)
    ax1.set_ylabel('基尼系数', fontsize=11)
    ax1.set_title('基尼系数对比（越低越平等）', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(scheme_names, rotation=45, ha='right')
    ax1.set_ylim(0, max(gini_values) * 1.2 if gini_values else 1)
    ax1.grid(True, alpha=0.3, axis='y')

    # 在柱子上添加数值
    for bar, val in zip(bars1, gini_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    # 平等度评分（越高越好）
    bars2 = ax2.bar(x, equality_values, width, color='#2ca02c', alpha=0.8)
    ax2.set_xlabel('分配方案', fontsize=11)
    ax2.set_ylabel('平等度评分', fontsize=11)
    ax2.set_title('平等度评分对比（越高越平等）', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(scheme_names, rotation=45, ha='right')
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3, axis='y')

    # 在柱子上添加数值
    for bar, val in zip(bars2, equality_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_complaint_risk(
    member_names: List[str],
    risk_scores: List[float],
    output_path: str
) -> str:
    """
    绘制抱怨风险热力图/柱状图

    Args:
        member_names: 成员姓名列表
        risk_scores: 各成员的抱怨风险评分
        output_path: 输出文件路径

    Returns:
        保存的文件路径
    """
    _ensure_chinese_font()

    fig, ax = plt.subplots(figsize=(10, 6))

    # 规范化风险评分到 0-100 范围（处理可能的极端值）
    normalized_scores = [min(100.0, max(0.0, s)) for s in risk_scores]

    # 按风险评分排序
    sorted_data = sorted(zip(member_names, normalized_scores), key=lambda x: x[1], reverse=True)
    sorted_names = [x[0] for x in sorted_data]
    sorted_scores = [x[1] for x in sorted_data]

    x = np.arange(len(sorted_names))
    colors = []
    for score in sorted_scores:
        if score > 70:
            colors.append('#d62728')  # 高风险 - 红色
        elif score > 40:
            colors.append('#ff7f0e')  # 中风险 - 橙色
        else:
            colors.append('#2ca02c')  # 低风险 - 绿色

    bars = ax.barh(x, sorted_scores, color=colors, alpha=0.8)
    ax.set_yticks(x)
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('抱怨风险评分', fontsize=11)
    ax.set_title('科室成员抱怨风险评估', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3, axis='x')

    # 添加风险等级分隔线
    ax.axvline(x=40, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='中等风险线')
    ax.axvline(x=70, color='red', linestyle='--', linewidth=1, alpha=0.7, label='高风险线')
    ax.legend(loc='upper right', fontsize=9)

    # 在柱子上添加数值
    for bar, score in zip(bars, sorted_scores):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f'{score:.1f}', ha='left', va='center', fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_fairness_score_comparison(
    scheme_names: List[str],
    fairness_scores: List[float],
    output_path: str
) -> str:
    """
    绘制公平感评分对比图

    Args:
        scheme_names: 方案名称列表
        fairness_scores: 各方案的公平感评分
        output_path: 输出文件路径

    Returns:
        保存的文件路径
    """
    _ensure_chinese_font()

    fig, ax = plt.subplots(figsize=(10, 6))

    # 按分数排序
    sorted_data = sorted(zip(scheme_names, fairness_scores), key=lambda x: x[1], reverse=True)
    sorted_names = [x[0] for x in sorted_data]
    sorted_scores = [x[1] for x in sorted_data]

    x = np.arange(len(sorted_names))
    colors = plt.cm.RdYlGn([s/100 for s in sorted_scores])  # 红黄绿色阶

    bars = ax.bar(x, sorted_scores, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_names, rotation=45, ha='right')
    ax.set_xlabel('分配方案', fontsize=11)
    ax.set_ylabel('公平感评分', fontsize=11)
    ax.set_title('公平感评分对比', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')

    # 在柱子上添加数值
    for bar, score in zip(bars, sorted_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{score:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def generate_all_charts(
    analysis_result: Any,
    output_dir: str = "data"
) -> Dict[str, str]:
    """
    从分析结果生成所有图表

    Args:
        analysis_result: AnalysisResult 对象
        output_dir: 输出目录

    Returns:
        包含各图表文件路径的字典
    """
    os.makedirs(output_dir, exist_ok=True)

    chart_paths = {}

    # 1. 洛伦兹曲线
    lorenz_data = {}
    for scheme_name, metrics in analysis_result.scheme_metrics.items():
        dist = metrics.get("distribution", {})
        if dist:
            values = list(dist.values())
            from .fairness_engine import lorenz_curve
            cum_pop, cum_income = lorenz_curve(values)
            lorenz_data[scheme_name] = (cum_pop, cum_income)

    if lorenz_data:
        lorenz_path = os.path.join(output_dir, "lorenz_curve.png")
        plot_lorenz_curve(lorenz_data, lorenz_path)
        chart_paths["lorenz_curve"] = lorenz_path

    # 2. 方案对比（基尼系数 + 平等度）
    scheme_names = list(analysis_result.scheme_metrics.keys())
    gini_values = [analysis_result.scheme_metrics[s].get("gini", 0) for s in scheme_names]
    equality_values = [analysis_result.scheme_metrics[s].get("equality", 0) for s in scheme_names]

    if scheme_names:
        comparison_path = os.path.join(output_dir, "scheme_comparison.png")
        plot_scheme_comparison(scheme_names, gini_values, equality_values, comparison_path)
        chart_paths["scheme_comparison"] = comparison_path

    # 3. 抱怨风险
    member_names = [r['member_name'] for r in analysis_result.risk_assessments]
    risk_scores = [r['risk_score'] for r in analysis_result.risk_assessments]

    if member_names:
        risk_path = os.path.join(output_dir, "complaint_risk.png")
        plot_complaint_risk(member_names, risk_scores, risk_path)
        chart_paths["complaint_risk"] = risk_path

    # 4. 公平感评分对比
    fairness_scores = [analysis_result.scheme_metrics[s].get("fairness_score", 0) for s in scheme_names]

    if scheme_names:
        fairness_path = os.path.join(output_dir, "fairness_score_comparison.png")
        plot_fairness_score_comparison(scheme_names, fairness_scores, fairness_path)
        chart_paths["fairness_score_comparison"] = fairness_path

    return chart_paths


if __name__ == "__main__":
    # 简单测试
    print("=== 可视化模块测试 ===")

    # 测试洛伦兹曲线
    print("\n1. 洛伦兹曲线测试")
    lorenz_data = {
        "方案A": ([0, 0.25, 0.5, 0.75, 1.0], [0, 0.2, 0.4, 0.7, 1.0]),
        "方案B": ([0, 0.25, 0.5, 0.75, 1.0], [0, 0.3, 0.55, 0.8, 1.0]),
    }
    path = plot_lorenz_curve(lorenz_data, "data/test_lorenz.png")
    print(f"   洛伦兹曲线已保存: {path}")

    # 测试方案对比
    print("\n2. 方案对比图测试")
    schemes = ["平均分配", "年资系数", "贡献系数"]
    gini = [0.05, 0.25, 0.35]
    equality = [95, 70, 60]
    path = plot_scheme_comparison(schemes, gini, equality, "data/test_comparison.png")
    print(f"   方案对比图已保存: {path}")

    # 测试抱怨风险
    print("\n3. 抱怨风险图测试")
    members = ["张三", "李四", "王五", "赵六"]
    risks = [85, 55, 30, 15]
    path = plot_complaint_risk(members, risks, "data/test_risk.png")
    print(f"   抱怨风险图已保存: {path}")

    # 测试公平感评分
    print("\n4. 公平感评分对比测试")
    path = plot_fairness_score_comparison(schemes, [95, 75, 60], "data/test_fairness.png")
    print(f"   公平感评分对比图已保存: {path}")

    print("\n=== 测试完成 ===")