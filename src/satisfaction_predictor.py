"""
抱怨率预测模型

基于公平感指数预测各成员满意度，输出潜在抱怨风险名单。
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
from .data_models import Employee, Department


def predict_satisfaction(member: Employee, actual: float, expected: float) -> float:
    """
    预测成员满意度

    基于期望分配与实际分配的差异计算满意度评分（0-100）

    Args:
        member: 员工对象
        actual: 实际分配金额
        expected: 期望分配金额（基于 Shapley 或其他公平标准）

    Returns:
        满意度评分（0-100）
    """
    if expected <= 0:
        # 无法判断时返回中立值
        return 50.0

    # 计算实际/期望比例
    ratio = actual / expected

    if ratio >= 1.0:
        # 实际分配不少于期望，满意度高
        # 但过高说明可能占了便宜，上限 95
        satisfaction = min(95.0, 70.0 + 30.0 * min(ratio - 1.0, 0.5))
    else:
        # 实际分配低于期望，满意度下降
        # 比例越低，满意度越低
        deficit = 1.0 - ratio
        satisfaction = max(0.0, 70.0 * (1.0 - deficit ** 0.5))

    # 考虑年资调节：年资越高对分配差异容忍度略高
    seniority_factor = 1.0 + 0.05 * min(member.seniority / 20.0, 1.0)
    satisfaction = min(100.0, satisfaction * seniority_factor)

    return round(satisfaction, 2)


def complaint_risk_score(
    members: List[Employee],
    scheme_name: str,
    actual_distribution: Dict[str, float],
    expected_distribution: Dict[str, float]
) -> Dict[str, float]:
    """
    计算各成员的抱怨风险评分

    Args:
        members: 成员列表
        scheme_name: 方案名称（用于日志）
        actual_distribution: 实际分配字典
        expected_distribution: 期望分配字典（基于 Shapley 值）

    Returns:
        抱怨风险评分字典（0-100，越高风险越大）
    """
    risk_scores = {}

    for member in members:
        actual = actual_distribution.get(member.name, 0.0)
        expected = expected_distribution.get(member.name, 0.0)

        # 满意度
        satisfaction = predict_satisfaction(member, actual, expected)

        # 抱怨风险 = 100 - 满意度（当实际 < 期望时）
        if actual < expected:
            deficit_ratio = (expected - actual) / expected if expected > 0 else 0
            # 非线性风险：差距越大风险增长越快
            risk = min(100.0, 50.0 + 50.0 * (deficit_ratio ** 0.7))
        else:
            # 实际 >= 期望，低风险
            surplus_ratio = (actual - expected) / expected if expected > 0 else 0
            risk = max(0.0, 30.0 * (surplus_ratio ** 1.5))

        # 岗位调节：护士对夜班补偿更敏感
        position_adjustment = 1.0
        if member.position.value == "护士":
            # 护士对夜班不公平更敏感
            if member.night_shift_ratio > 0.3:
                position_adjustment = 1.2
        elif member.position.value == "医生":
            # 医生对贡献系数更敏感
            if member.contribution_score > 1.5:
                position_adjustment = 1.1

        risk_scores[member.name] = round(risk * position_adjustment, 2)

    return risk_scores


def high_risk_members(
    members: List[Employee],
    risk_scores: Dict[str, float],
    threshold: float = 60.0
) -> List[Dict[str, Any]]:
    """
    识别高风险成员

    Args:
        members: 成员列表
        risk_scores: 抱怨风险评分字典
        threshold: 风险阈值（默认 60）

    Returns:
        高风险成员信息列表
    """
    high_risk = []

    for member in members:
        score = risk_scores.get(member.name, 0.0)
        if score >= threshold:
            high_risk.append({
                "name": member.name,
                "position": member.position.value,
                "risk_score": score,
                "reason": _get_risk_reason(member, score)
            })

    # 按风险评分降序排序
    high_risk.sort(key=lambda x: x["risk_score"], reverse=True)

    return high_risk


def _get_risk_reason(member: Employee, risk_score: float) -> str:
    """
    生成风险原因描述

    Args:
        member: 员工对象
        risk_score: 风险评分

    Returns:
        风险原因描述字符串
    """
    reasons = []

    if member.seniority > 15:
        reasons.append("高年资")

    if member.night_shift_ratio > 0.3:
        reasons.append(f"夜班占比{round(member.night_shift_ratio * 100)}%")

    if member.contribution_score < 0.8:
        reasons.append("贡献系数偏低")

    if member.technical_difficulty > 1.5:
        reasons.append("技术难度高")

    if not reasons:
        reasons.append("综合分配不满")

    return "、".join(reasons)


def generate_complaint_report(
    department: Department,
    scheme_name: str,
    actual_distribution: Dict[str, float],
    expected_distribution: Dict[str, float],
    risk_scores: Dict[str, float],
    threshold: float = 60.0
) -> Dict[str, Any]:
    """
    生成抱怨风险报告

    Args:
        department: 科室对象
        scheme_name: 方案名称
        actual_distribution: 实际分配字典
        expected_distribution: 期望分配字典
        risk_scores: 抱怨风险评分字典
        threshold: 风险阈值

    Returns:
        抱怨风险报告字典
    """
    high_risk = high_risk_members(department.members, risk_scores, threshold)

    # 计算整体风险指标
    all_scores = list(risk_scores.values())
    avg_risk = np.mean(all_scores) if all_scores else 0.0
    max_risk = max(all_scores) if all_scores else 0.0
    high_risk_count = len(high_risk)

    report = {
        "department_name": department.name,
        "scheme_name": scheme_name,
        "total_members": len(department.members),
        "high_risk_count": high_risk_count,
        "high_risk_percentage": round(100 * high_risk_count / len(department.members), 1) if department.members else 0,
        "average_risk_score": round(avg_risk, 2),
        "max_risk_score": round(max_risk, 2),
        "threshold": threshold,
        "high_risk_members": high_risk,
        "recommendation": _generate_recommendation(high_risk_count, avg_risk, max_risk)
    }

    return report


def _generate_recommendation(high_risk_count: int, avg_risk: float, max_risk: float) -> str:
    """
    根据风险指标生成建议

    Args:
        high_risk_count: 高风险成员数量
        avg_risk: 平均风险评分
        max_risk: 最高风险评分

    Returns:
        建议字符串
    """
    if max_risk >= 80:
        return "⚠️ 存在极高风险成员，建议重新评估分配方案或与相关人员沟通"
    elif max_risk >= 60 or high_risk_count >= 3:
        return "⚡ 存在较多高风险成员，建议关注并适时调整"
    elif avg_risk >= 50:
        return "📋 平均风险偏高，建议监控投诉动向"
    else:
        return "✅ 整体风险可控，可继续执行"


def print_complaint_report(report: Dict[str, Any]) -> str:
    """
    格式化输出抱怨风险报告

    Args:
        report: 抱怨风险报告字典

    Returns:
        格式化的报告字符串
    """
    lines = []
    lines.append("=" * 60)
    lines.append(f"科室: {report['department_name']}")
    lines.append(f"分配方案: {report['scheme_name']}")
    lines.append("=" * 60)
    lines.append(f"总成员数: {report['total_members']}")
    lines.append(f"高风险人数: {report['high_risk_count']} ({report['high_risk_percentage']}%)")
    lines.append(f"平均风险评分: {report['average_risk_score']}")
    lines.append(f"最高风险评分: {report['max_risk_score']}")
    lines.append(f"风险阈值: {report['threshold']}")
    lines.append("-" * 60)

    if report['high_risk_members']:
        lines.append("高风险成员详情:")
        for i, member in enumerate(report['high_risk_members'], 1):
            lines.append(f"  {i}. {member['name']} ({member['position']})")
            lines.append(f"     风险评分: {member['risk_score']}")
            lines.append(f"     原因: {member['reason']}")
    else:
        lines.append("无高风险成员")

    lines.append("-" * 60)
    lines.append(f"建议: {report['recommendation']}")
    lines.append("=" * 60)

    return "\n".join(lines)


if __name__ == "__main__":
    # 简单测试
    from .data_models import Position

    print("=== 抱怨率预测模型测试 ===\n")

    # 创建测试成员
    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
        Employee("孙七", Position.NURSE, 20, 0.8, 0.5, 1.0),
    ]

    department = Department("测试科室", 10000.0, members)

    # 模拟分配
    actual_distribution = {
        "张三": 2000,
        "李四": 2500,
        "王五": 3000,
        "赵六": 1500,
        "孙七": 1000,
    }

    # 期望分配（基于 Shapley）
    expected_distribution = {
        "张三": 1800,
        "李四": 2200,
        "王五": 2800,
        "赵六": 1600,
        "孙七": 1600,
    }

    # 计算抱怨风险
    risk_scores = complaint_risk_score(
        members, "综合分配", actual_distribution, expected_distribution
    )

    print("各成员抱怨风险评分:")
    for name, score in risk_scores.items():
        print(f"  {name}: {score:.2f}")

    # 生成报告
    report = generate_complaint_report(
        department, "综合分配", actual_distribution, expected_distribution, risk_scores
    )

    print("\n" + print_complaint_report(report))

    print("\n=== 测试完成 ===")