"""
敏感性分析模块

分析当某个成员的贡献系数变化时，对整体公平感的影响程度。
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np

from .data_models import Employee, Department
from .analyzer import analyze_department, AnalysisResult
from .fairness_engine import shapley_value, build_coalition_values


class SensitivityResult:
    """敏感性分析结果"""
    def __init__(
        self,
        member_name: str,
        original_value: float,
        value_range: List[float],
        fairness_scores: List[float],
        gini_values: List[float],
        equality_values: List[float],
        equity_values: List[float],
        impact_score: float
    ):
        self.member_name = member_name
        self.original_value = original_value
        self.value_range = value_range
        self.fairness_scores = fairness_scores
        self.gini_values = gini_values
        self.equality_values = equality_values
        self.equity_values = equity_values
        self.impact_score = impact_score


def sensitivity_analysis(
    member: Employee,
    value_range: List[float],
    department: Department
) -> SensitivityResult:
    """
    分析某个成员的贡献系数变化对整体公平感的影响

    Args:
        member: 要分析的成员
        value_range: 贡献系数变化范围（如 [0.5, 0.75, 1.0, 1.25, 1.5]）
        department: 科室数据（包含原始成员信息）

    Returns:
        SensitivityResult: 敏感性分析结果
    """
    fairness_scores = []
    gini_values = []
    equality_values = []
    equity_values = []

    original_value = member.contribution_score

    for value in value_range:
        # 创建修改后的成员副本
        modified_members = []
        for m in department.members:
            if m.name == member.name:
                # 创建修改后的成员
                from .data_models import Position
                modified_member = Employee(
                    name=m.name,
                    position=m.position,
                    seniority=m.seniority,
                    contribution_score=value,
                    night_shift_ratio=m.night_shift_ratio,
                    technical_difficulty=m.technical_difficulty
                )
                modified_members.append(modified_member)
            else:
                modified_members.append(m)

        # 创建修改后的科室
        from .data_models import Department
        modified_dept = Department(
            name=department.name,
            bonus_total=department.bonus_total,
            members=modified_members
        )

        # 运行分析
        result = analyze_department(modified_dept)

        # 记录指标
        scheme_metrics = result.scheme_metrics
        if result.best_scheme in scheme_metrics:
            metrics = scheme_metrics[result.best_scheme]
            fairness_scores.append(metrics.get("fairness_score", 0))
            gini_values.append(metrics.get("gini", 0))
            equality_values.append(metrics.get("equality", 0))
            equity_values.append(metrics.get("equity", 0))
        else:
            fairness_scores.append(0)
            gini_values.append(0)
            equality_values.append(0)
            equity_values.append(0)

    # 计算影响分数（基于公平感评分的变化）
    if len(fairness_scores) >= 2:
        max_change = max(abs(f - fairness_scores[0]) for f in fairness_scores)
        impact_score = min(100.0, max_change * 10)  # 归一化到 0-100
    else:
        impact_score = 0.0

    return SensitivityResult(
        member_name=member.name,
        original_value=original_value,
        value_range=value_range,
        fairness_scores=fairness_scores,
        gini_values=gini_values,
        equality_values=equality_values,
        equity_values=equity_values,
        impact_score=impact_score
    )


def sensitivity_analysis_for_all(
    department: Department,
    value_range: Optional[List[float]] = None
) -> List[SensitivityResult]:
    """
    对所有成员进行敏感性分析

    Args:
        department: 科室数据
        value_range: 可选的贡献系数变化范围，默认使用 [-50%, -25%, 0, +25%, +50%]

    Returns:
        List[SensitivityResult]: 所有成员的敏感性分析结果列表
    """
    if value_range is None:
        # 默认使用相对变化范围
        base_value = 1.0
        value_range = [base_value * (1 + delta) for delta in [-0.5, -0.25, 0, 0.25, 0.5]]

    results = []
    for member in department.members:
        result = sensitivity_analysis(member, value_range, department)
        results.append(result)

    # 按影响分数排序
    results.sort(key=lambda x: x.impact_score, reverse=True)
    return results


def find_critical_points(
    sensitivity_result: SensitivityResult,
    threshold: float = 5.0
) -> List[Tuple[float, str]]:
    """
    找出敏感性的临界点（指标发生显著变化的位置）

    Args:
        sensitivity_result: 敏感性分析结果
        threshold: 变化阈值（默认 5%）

    Returns:
        List[Tuple[float, str]]: [(值, 描述), ...] 临界点列表
    """
    critical_points = []
    fairness_scores = sensitivity_result.fairness_scores
    value_range = sensitivity_result.value_range

    if len(fairness_scores) < 2:
        return critical_points

    # 检查每个点是否发生显著变化
    baseline = fairness_scores[0]  # 使用原始值对应的分数作为基准

    for i, (value, score) in enumerate(zip(value_range, fairness_scores)):
        change = abs(score - baseline)
        if change > threshold:
            direction = "上升" if score > baseline else "下降"
            critical_points.append((value, f"公平感评分{direction} {change:.1f}"))

    # 检查是否有关键拐点（变化率最大的点）
    if len(fairness_scores) >= 3:
        changes = [fairness_scores[i+1] - fairness_scores[i] for i in range(len(fairness_scores)-1)]
        max_change_idx = changes.index(max(changes, key=abs))
        if abs(changes[max_change_idx]) > threshold * 2:
            critical_points.append(
                (value_range[max_change_idx + 1],
                 f"拐点: 变化率最大 ({changes[max_change_idx]:.1f})")
            )

    return critical_points


def plot_sensitivity_curves(
    sensitivity_results: List[SensitivityResult],
    output_path: str
) -> Dict[str, str]:
    """
    生成敏感性分析曲线图

    Args:
        sensitivity_results: 敏感性分析结果列表
        output_path: 输出目录

    Returns:
        Dict[str, str]: 图表路径字典
    """
    import matplotlib.pyplot as plt
    import os

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
    plt.rcParams['axes.unicode_minus'] = False

    os.makedirs(output_path, exist_ok=True)
    chart_paths = {}

    # 图1：所有成员的公平感评分变化曲线
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    for result in sensitivity_results:
        ax1.plot(result.value_range, result.fairness_scores, marker='o', label=result.member_name)

    ax1.set_xlabel('贡献系数')
    ax1.set_ylabel('公平感评分')
    ax1.set_title('各成员贡献系数变化的公平感影响')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=sensitivity_results[0].fairness_scores[0] if sensitivity_results else 0,
                color='gray', linestyle='--', alpha=0.5)

    path1 = os.path.join(output_path, 'sensitivity_fairness.png')
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    chart_paths['fairness_curve'] = path1

    # 图2：影响分数排名
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    member_names = [r.member_name for r in sensitivity_results]
    impact_scores = [r.impact_score for r in sensitivity_results]

    # 按影响分数排序
    sorted_indices = sorted(range(len(impact_scores)), key=lambda i: impact_scores[i], reverse=True)
    sorted_names = [member_names[i] for i in sorted_indices]
    sorted_scores = [impact_scores[i] for i in sorted_indices]

    colors = ['#f56c6c' if s > 50 else '#e6a23c' if s > 25 else '#67c23a' for s in sorted_scores]
    bars = ax2.barh(sorted_names, sorted_scores, color=colors)

    ax2.set_xlabel('影响分数')
    ax2.set_title('成员贡献系数变化的敏感度排名')
    ax2.grid(True, alpha=0.3, axis='x')

    # 添加数值标签
    for bar, score in zip(bars, sorted_scores):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f'{score:.1f}', va='center')

    ax2.set_xlim(0, max(impact_scores) * 1.15 if max(impact_scores) > 0 else 10)

    path2 = os.path.join(output_path, 'sensitivity_ranking.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    chart_paths['impact_ranking'] = path2

    # 图3：基尼系数变化热力图
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    gini_matrix = [r.gini_values for r in sensitivity_results]

    im = ax3.imshow(gini_matrix, cmap='RdYlGn_r', aspect='auto')
    ax3.set_yticks(range(len(member_names)))
    ax3.set_yticklabels(member_names)

    # 获取 value_range 作为 x 轴标签
    if sensitivity_results:
        ax3.set_xticks(range(len(sensitivity_results[0].value_range)))
        ax3.set_xticklabels([f'{v:.2f}' for v in sensitivity_results[0].value_range])
    ax3.set_xlabel('贡献系数')
    ax3.set_ylabel('成员')
    ax3.set_title('各成员贡献系数变化的基尼系数影响热力图')

    # 添加数值标注
    for i in range(len(sensitivity_results)):
        for j in range(len(sensitivity_results[i].gini_values)):
            text = ax3.text(j, i, f'{sensitivity_results[i].gini_values[j]:.3f}',
                           ha='center', va='center', fontsize=8,
                           color='white' if gini_matrix[i][j] > 0.3 else 'black')

    plt.colorbar(im, ax=ax3, label='基尼系数')
    path3 = os.path.join(output_path, 'sensitivity_gini_heatmap.png')
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    plt.close()
    chart_paths['gini_heatmap'] = path3

    # 图4：综合敏感性分析雷达图（影响最大的前5名）
    if len(sensitivity_results) > 5:
        top_results = sensitivity_results[:5]
    else:
        top_results = sensitivity_results

    fig4, ax4 = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # 为每个成员绘制一条线
    angles = np.linspace(0, 2 * np.pi, len(top_results[0].value_range), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    for result in top_results:
        values = result.fairness_scores.copy()
        values += values[:1]  # 闭合
        ax4.plot(angles, values, 'o-', linewidth=2, label=result.member_name)
        ax4.fill(angles, values, alpha=0.1)

    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels([f'{v:.2f}' for v in top_results[0].value_range])
    ax4.set_title('高敏感度成员公平感响应曲线', pad=20)
    ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    path4 = os.path.join(output_path, 'sensitivity_radar.png')
    plt.savefig(path4, dpi=150, bbox_inches='tight')
    plt.close()
    chart_paths['sensitivity_radar'] = path4

    return chart_paths


def get_sensitivity_summary(
    sensitivity_results: List[SensitivityResult],
    top_n: int = 3
) -> Dict[str, Any]:
    """
    获取敏感性分析摘要

    Args:
        sensitivity_results: 敏感性分析结果列表
        top_n: 返回前 N 个高敏感度成员

    Returns:
        Dict[str, Any]: 摘要信息
    """
    summary = {
        "total_members": len(sensitivity_results),
        "high_sensitivity_count": sum(1 for r in sensitivity_results if r.impact_score > 50),
        "medium_sensitivity_count": sum(1 for r in sensitivity_results if 25 < r.impact_score <= 50),
        "low_sensitivity_count": sum(1 for r in sensitivity_results if r.impact_score <= 25),
        "top_sensitive_members": [],
        "most_stable_members": [],
    }

    # 排序
    sorted_by_impact = sorted(sensitivity_results, key=lambda x: x.impact_score, reverse=True)
    sorted_by_stability = sorted(sensitivity_results, key=lambda x: x.impact_score)

    # 前 N 个高敏感度
    for result in sorted_by_impact[:top_n]:
        summary["top_sensitive_members"].append({
            "name": result.member_name,
            "impact_score": round(result.impact_score, 2),
            "original_value": result.original_value,
        })

    # 前 N 个最稳定
    for result in sorted_by_stability[:top_n]:
        summary["most_stable_members"].append({
            "name": result.member_name,
            "impact_score": round(result.impact_score, 2),
            "original_value": result.original_value,
        })

    return summary


if __name__ == "__main__":
    # 简单测试
    from data_models import Employee, Department, Position

    # 创建测试科室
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

    print("=== 敏感性分析测试 ===")
    print(f"科室: {dept.name}, 成员数: {dept.member_count}")

    # 对第一个成员进行敏感性分析
    result = sensitivity_analysis(members[0], [0.8, 1.0, 1.2, 1.4, 1.6], dept)

    print(f"\n成员: {result.member_name}")
    print(f"原始贡献系数: {result.original_value}")
    print(f"影响分数: {result.impact_score:.2f}")
    print("\n公平感评分变化:")
    for v, score in zip(result.value_range, result.fairness_scores):
        print(f"  {v:.2f}: {score:.2f}")

    print("\n=== 测试完成 ===")