"""
分配方案生成器

实现多种分配方案（平均分配、年资系数、技术系数、综合系数、自定义权重）的自动生成和评分。
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
from .data_models import Employee, Department


def equal_distribution(total: float, members: List[Employee]) -> Dict[str, float]:
    """
    平均分配方案

    Args:
        total: 奖金总额
        members: 成员列表

    Returns:
        各成员分配金额字典
    """
    n = len(members)
    if n <= 0:
        return {}
    per_person = total / n
    return {member.name: per_person for member in members}


def seniority_based_distribution(total: float, members: List[Employee]) -> Dict[str, float]:
    """
    年资系数分配方案

    根据成员年资占科室总年资的比例进行分配

    Args:
        total: 奖金总额
        members: 成员列表

    Returns:
        各成员分配金额字典
    """
    if not members:
        return {}

    total_seniority = sum(m.seniority for m in members)
    if total_seniority == 0:
        # 年资相同时转为平均分配
        return equal_distribution(total, members)

    distribution = {}
    for member in members:
        ratio = member.seniority / total_seniority
        distribution[member.name] = total * ratio

    return distribution


def contribution_based_distribution(total: float, members: List[Employee]) -> Dict[str, float]:
    """
    贡献系数分配方案

    根据成员贡献系数占科室总贡献系数的比例进行分配

    Args:
        total: 奖金总额
        members: 成员列表

    Returns:
        各成员分配金额字典
    """
    if not members:
        return {}

    total_contribution = sum(m.contribution_score for m in members)
    if total_contribution == 0:
        return equal_distribution(total, members)

    distribution = {}
    for member in members:
        ratio = member.contribution_score / total_contribution
        distribution[member.name] = total * ratio

    return distribution


def weighted_distribution(
    total: float,
    members: List[Employee],
    weights: Dict[str, float]
) -> Dict[str, float]:
    """
    加权分配方案

    根据自定义权重综合计算分配金额

    Args:
        total: 奖金总额
        members: 成员列表
        weights: 权重字典，包含以下键值对:
            - seniority: 年资权重
            - contribution: 贡献系数权重
            - night_shift: 夜班权重
            - technical: 技术难度权重

    Returns:
        各成员分配金额字典
    """
    if not members:
        return {}

    # 归一化权重
    total_weight = sum(weights.values())
    if total_weight == 0:
        weights = {"seniority": 0.25, "contribution": 0.25, "night_shift": 0.25, "technical": 0.25}
        total_weight = 1.0

    norm_weights = {k: v / total_weight for k, v in weights.items()}

    # 计算各成员的加权综合系数
    member_scores = {}
    total_score = 0.0

    for member in members:
        # 年资分数（归一化到 0-1，假设最大年资 30 年）
        seniority_score = min(member.seniority / 30.0, 1.0)

        # 贡献分数（已在 0.5-2.0 范围内）
        contribution_score = (member.contribution_score - 0.5) / 1.5

        # 夜班分数
        night_shift_score = member.night_shift_ratio

        # 技术难度分数（归一化到 0-1）
        technical_score = (member.technical_difficulty - 0.5) / 1.5

        # 加权综合分数
        composite_score = (
            norm_weights["seniority"] * seniority_score +
            norm_weights["contribution"] * contribution_score +
            norm_weights["night_shift"] * night_shift_score +
            norm_weights["technical"] * technical_score
        )

        member_scores[member.name] = max(0.01, composite_score)  # 避免零值
        total_score += member_scores[member.name]

    # 按比例分配
    distribution = {}
    for member in members:
        ratio = member_scores[member.name] / total_score
        distribution[member.name] = total * ratio

    return distribution


def mixed_distribution(total: float, members: List[Employee]) -> Dict[str, float]:
    """
    综合分配方案（年资+贡献+夜班+技术难度各占25%）

    Args:
        total: 奖金总额
        members: 成员列表

    Returns:
        各成员分配金额字典
    """
    weights = {
        "seniority": 0.25,
        "contribution": 0.25,
        "night_shift": 0.25,
        "technical": 0.25
    }
    return weighted_distribution(total, members, weights)


def compare_schemes(
    schemes: Dict[str, Dict[str, float]]
) -> Dict[str, Any]:
    """
    对比多方案公平感指标

    Args:
        schemes: 方案字典，key 为方案名称，value 为分配字典

    Returns:
        各方案对比结果字典
    """
    from .fairness_engine import gini_coefficient, equality_score, equity_score

    results = {}

    for scheme_name, distribution in schemes.items():
        values = list(distribution.values())

        if not values:
            results[scheme_name] = {
                "gini": 0.0,
                "equality": 0.0,
                "equity": 0.0,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "std": 0.0,
            }
            continue

        arr = np.array(values)

        results[scheme_name] = {
            "gini": gini_coefficient(values),
            "equality": equality_score(values),
            "equity": equity_score(values),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        }

    return results


def rank_schemes(comparison: Dict[str, Any], metric: str = "equality") -> List[Tuple[str, float]]:
    """
    根据指定指标对方案排序

    Args:
        comparison: compare_schemes 返回的对比结果
        metric: 指标名称（equality, equity, gini, mean）

    Returns:
        排序后的方案列表（降序）
    """
    ranked = []
    for scheme_name, metrics in comparison.items():
        if metric == "equality" or metric == "equity":
            # 这两个指标越高越好
            ranked.append((scheme_name, metrics.get(metric, 0.0)))
        elif metric == "gini":
            # 基尼系数越低越好
            ranked.append((scheme_name, -metrics.get(metric, 0.0)))
        elif metric == "mean":
            # 均值越高越好
            ranked.append((scheme_name, metrics.get(metric, 0.0)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def generate_all_schemes(
    total: float,
    members: List[Employee]
) -> Dict[str, Dict[str, float]]:
    """
    生成所有标准分配方案

    Args:
        total: 奖金总额
        members: 成员列表

    Returns:
        所有方案的字典
    """
    schemes = {}

    # 1. 平均分配
    schemes["平均分配"] = equal_distribution(total, members)

    # 2. 年资系数分配
    schemes["年资系数"] = seniority_based_distribution(total, members)

    # 3. 贡献系数分配
    schemes["贡献系数"] = contribution_based_distribution(total, members)

    # 4. 综合分配（混合权重）
    schemes["综合分配"] = mixed_distribution(total, members)

    # 5. 护理岗偏好权重（年资+夜班为主）
    nurse_weights = {
        "seniority": 0.35,
        "contribution": 0.20,
        "night_shift": 0.30,
        "technical": 0.15
    }
    schemes["护理岗偏好"] = weighted_distribution(total, members, nurse_weights)

    # 6. 医生岗偏好权重（贡献+技术难度为主）
    doctor_weights = {
        "seniority": 0.15,
        "contribution": 0.35,
        "night_shift": 0.10,
        "technical": 0.40
    }
    schemes["医生岗偏好"] = weighted_distribution(total, members, doctor_weights)

    return schemes


if __name__ == "__main__":
    # 简单测试
    print("=== 分配方案生成器测试 ===")

    # 创建测试成员
    from .data_models import Position

    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.NURSE, 8, 1.5, 0.4, 1.2),
        Employee("王五", Position.DOCTOR, 10, 1.8, 0.2, 1.5),
        Employee("赵六", Position.TECHNICIAN, 3, 1.0, 0.1, 0.8),
    ]

    total = 10000.0

    print(f"\n奖金总额: {total} 元")
    print(f"成员数量: {len(members)} 人")

    # 生成所有方案
    schemes = generate_all_schemes(total, members)

    # 对比所有方案
    comparison = compare_schemes(schemes)

    print("\n各方案分配结果:")
    for name, dist in schemes.items():
        print(f"\n{name}:")
        for member_name, amount in dist.items():
            print(f"  {member_name}: {amount:.2f} 元")

    print("\n\n各方案指标对比:")
    print("-" * 80)
    print(f"{'方案':<12} {'基尼系数':>10} {'平等度':>10} {'公平度':>10} {'最小值':>10} {'最大值':>10}")
    print("-" * 80)

    for name, metrics in comparison.items():
        print(f"{name:<12} {metrics['gini']:>10.4f} {metrics['equality']:>10.2f} {metrics['equity']:>10.2f} {metrics['min']:>10.2f} {metrics['max']:>10.2f}")

    # 排序
    print("\n\n按平等度排序（降序）:")
    ranked = rank_schemes(comparison, "equality")
    for i, (name, score) in enumerate(ranked, 1):
        print(f"  {i}. {name}: {score:.2f}")

    print("\n=== 测试完成 ===")