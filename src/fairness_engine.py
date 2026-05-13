"""
公平感效用函数引擎

实现 Shapley 值计算和基尼系数计算引擎，评估分配方案的公平性。
"""

from typing import List, Dict, Tuple, Any
from itertools import combinations
import numpy as np


def shapley_value(players: List[str], values: Dict[frozenset, float]) -> Dict[str, float]:
    """
    计算各成员的 Shapley 值

    Args:
        players: 玩家列表（员工姓名）
        values: 联盟价值字典，key 为联盟的玩家集合，value 为联盟收益

    Returns:
        各玩家的 Shapley 值字典
    """
    n = len(players)
    shapley_values = {player: 0.0 for player in players}

    for i, player in enumerate(players):
        for coalition in values.keys():
            if player in coalition:
                continue

            # 计算该玩家加入联盟后的边际贡献
            coalition_with_player = frozenset(list(coalition) + [player])

            # 获取联盟大小
            coalition_size = len(coalition)

            # 计算权重: (|S|)! * (n - |S| - 1)! / n!
            weight = factorial(coalition_size) * factorial(n - coalition_size - 1) / factorial(n)

            # 边际贡献 = v(S ∪ {i}) - v(S)
            marginal_contribution = values.get(coalition_with_player, 0) - values.get(coalition, 0)

            shapley_values[player] += weight * marginal_contribution

    return shapley_values


def factorial(n: int) -> float:
    """计算阶乘"""
    if n <= 1:
        return 1.0
    result = 1.0
    for i in range(2, n + 1):
        result *= i
    return result


def build_coalition_values(players: List[str], contributions: Dict[str, float]) -> Dict[frozenset, float]:
    """
    构建所有可能的联盟及其价值

    使用加权贡献作为联盟价值的基础:
    v(S) = sum(contributions[i]) for i in S

    Args:
        players: 玩家列表
        contributions: 各玩家的贡献值

    Returns:
        联盟价值字典
    """
    values = {}
    n = len(players)

    # 遍历所有可能的联盟（2^n 个）
    for mask in range(1 << n):
        coalition = frozenset(players[i] for i in range(n) if mask & (1 << i))
        # 联盟价值 = 联盟内所有成员的贡献之和
        values[coalition] = sum(contributions.get(p, 0) for p in coalition)

    return values


def gini_coefficient(distribution: List[float]) -> float:
    """
    计算基尼系数

    Args:
        distribution: 分配金额列表

    Returns:
        基尼系数（0-1，0 表示完全平等，1 表示完全不平等）
    """
    if not distribution:
        return 0.0

    arr = np.array(sorted(distribution))
    n = len(arr)

    if n == 0 or sum(arr) == 0:
        return 0.0

    # 计算基尼系数
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1) / n

    return float(np.clip(gini, 0.0, 1.0))


def lorenz_curve(distribution: List[float]) -> Tuple[List[float], List[float]]:
    """
    生成洛伦兹曲线数据

    Args:
        distribution: 分配金额列表

    Returns:
        (cumulative_population, cumulative_income) - 累计人口比例和累计收入比例
    """
    if not distribution:
        return [0.0, 1.0], [0.0, 1.0]

    sorted_dist = sorted(distribution)
    n = len(sorted_dist)

    cumulative_population = [0.0]
    cumulative_income = [0.0]

    total = sum(sorted_dist)
    if total == 0:
        return [0.0, 1.0], [0.0, 1.0]

    cum_sum = 0.0
    for value in sorted_dist:
        cum_sum += value
        cumulative_population.append((len(cumulative_population)) / n)
        cumulative_income.append(cum_sum / total)

    # 确保最后一个点是 (1, 1)
    if cumulative_population[-1] != 1.0:
        cumulative_population.append(1.0)
        cumulative_income.append(1.0)

    return cumulative_population, cumulative_income


def fairness_score(shapley: Dict[str, float], actual: Dict[str, float]) -> float:
    """
    综合公平感评分

    计算 Shapley 期望分配与实际分配之间的差异度，
    返回 0-100 的公平感评分（100 表示完全公平）

    Args:
        shapley: Shapley 值字典（期望分配）
        actual: 实际分配字典

    Returns:
        公平感评分（0-100）
    """
    if not shapley or not actual:
        return 0.0

    # 计算总金额
    total_shapley = sum(shapley.values())
    total_actual = sum(actual.values())

    if total_shapley == 0 or total_actual == 0:
        return 0.0

    # 归一化为比例
    shapley_ratio = {k: v / total_shapley for k, v in shapley.items()}
    actual_ratio = {k: actual.get(k, 0) / total_actual for k in shapley.keys()}

    # 计算加权绝对差
    total_diff = 0.0
    for player in shapley.keys():
        diff = abs(shapley_ratio[player] - actual_ratio[player])
        total_diff += diff * 0.5  # 加权（各占50%）

    # 转换为评分（差值越小，分数越高）
    fairness = max(0.0, 100.0 * (1.0 - total_diff))

    return float(fairness)


def equality_score(distribution: List[float]) -> float:
    """
    计算平等度评分

    使用变异系数（CV）的倒数来衡量平等度
    CV = 标准差 / 均值
    平等度 = 1 / (1 + CV)

    Args:
        distribution: 分配金额列表

    Returns:
        平等度评分（0-100）
    """
    if not distribution:
        return 100.0

    arr = np.array(distribution)
    mean = np.mean(arr)

    if mean == 0:
        return 100.0

    cv = np.std(arr) / mean
    equality = 100.0 / (1.0 + cv)

    return float(np.clip(equality, 0.0, 100.0))


def equity_score(distribution: List[float], weights: List[float] = None) -> float:
    """
    计算加权公平度评分

    考虑贡献权重后的公平度评分

    Args:
        distribution: 分配金额列表
        weights: 权重列表（与 distribution 对应）

    Returns:
        加权公平度评分（0-100）
    """
    if not distribution:
        return 100.0

    n = len(distribution)

    if weights is None:
        weights = [1.0] * n

    # 归一化权重
    total_weight = sum(weights)
    if total_weight == 0:
        weights = [1.0 / n] * n
    else:
        weights = [w / total_weight for w in weights]

    # 计算加权均值
    weighted_mean = sum(d * w for d, w in zip(distribution, weights))

    if weighted_mean == 0:
        return 100.0

    # 计算加权方差
    weighted_var = sum(w * (d - weighted_mean) ** 2 for d, w in zip(distribution, weights))
    weighted_std = np.sqrt(weighted_var)

    # 加权变异系数
    wcv = weighted_std / weighted_mean if weighted_mean != 0 else 0

    equity = 100.0 / (1.0 + wcv)

    return float(np.clip(equity, 0.0, 100.0))


def compute_all_fairness_metrics(
    distribution: List[float],
    contributions: Dict[str, float] = None,
    actual分配: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    计算所有公平性指标

    Args:
        distribution: 分配金额列表
        contributions: 各成员贡献值（用于计算 Shapley）
        actual分配: 实际分配字典

    Returns:
        包含所有指标的字典
    """
    metrics = {}

    # 基尼系数
    metrics["gini"] = gini_coefficient(distribution)

    # 洛伦兹曲线数据
    metrics["lorenz_curve"] = lorenz_curve(distribution)

    # 平等度
    metrics["equality"] = equality_score(distribution)

    # 加权公平度
    metrics["equity"] = equity_score(distribution)

    # 如果有贡献数据，计算 Shapley 值
    if contributions and actual分配:
        players = list(contributions.keys())
        values = build_coalition_values(players, contributions)
        shapley = shapley_value(players, values)

        # 计算公平感评分
        metrics["shapley_values"] = shapley
        metrics["fairness_score"] = fairness_score(shapley, actual分配)

    return metrics


if __name__ == "__main__":
    # 简单测试
    print("=== 公平感引擎测试 ===")

    # 测试基尼系数
    print("\n1. 基尼系数测试")
    # 完全平等分配
    equal_dist = [100, 100, 100, 100]
    print(f"   完全平等分配 {equal_dist}: Gini = {gini_coefficient(equal_dist):.4f}")

    # 完全不平等分配
    unequal_dist = [400, 0, 0, 0]
    print(f"   完全不平等分配 {unequal_dist}: Gini = {gini_coefficient(unequal_dist):.4f}")

    # 部分不平等
    partial_dist = [200, 150, 100, 50]
    print(f"   部分不平等分配 {partial_dist}: Gini = {gini_coefficient(partial_dist):.4f}")

    # 测试洛伦兹曲线
    print("\n2. 洛伦兹曲线测试")
    pop, income = lorenz_curve([100, 200, 300, 400])
    print(f"   人口累计: {[f'{p:.2f}' for p in pop]}")
    print(f"   收入累计: {[f'{i:.2f}' for i in income]}")

    # 测试 Shapley 值
    print("\n3. Shapley 值测试")
    players = ["Alice", "Bob", "Charlie"]
    contributions = {"Alice": 1.0, "Bob": 2.0, "Charlie": 3.0}
    values = build_coalition_values(players, contributions)
    shapley = shapley_value(players, values)
    print(f"   贡献: {contributions}")
    print(f"   Shapley 值: {shapley}")

    # 测试公平感评分
    print("\n4. 公平感评分测试")
    actual = {"Alice": 150, "Bob": 250, "Charlie": 400}
    score = fairness_score(shapley, actual)
    print(f"   实际分配: {actual}")
    print(f"   公平感评分: {score:.2f}")

    print("\n=== 测试完成 ===")