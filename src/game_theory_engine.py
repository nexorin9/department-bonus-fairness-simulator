"""
博弈论均衡计算引擎

使用 nashpy 实现纳什均衡计算，寻找在给定贡献系数下的稳定分配方案。
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import nashpy as nash
from dataclasses import dataclass


@dataclass
class GameResult:
    """博弈结果数据类"""
    equilibrium: Tuple[np.ndarray, np.ndarray]  # 混合策略均衡 (row_strategy, col_strategy)
    distribution: Dict[str, float]  # 稳定分配方案
    utilities: np.ndarray  # 效用矩阵
    convergence_history: List[float] = None  # 收敛历史


def build_payoff_matrix(
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建支付矩阵

    基于成员的贡献系数构建双人零和博弈的支付矩阵。
    当成员数 > 2 时，分解为多对博弈。

    Args:
        members: 成员列表（Employee 对象）
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        (row_payoff, col_payoff) - 两个玩家的支付矩阵
    """
    n = len(members)
    if n < 2:
        raise ValueError("成员数量至少为 2 才能构建博弈")

    # 获取贡献值
    contributions = []
    for m in members:
        if hasattr(m, contribution_key):
            contributions.append(getattr(m, contribution_key))
        elif isinstance(m, dict):
            contributions.append(m.get(contribution_key, 1.0))
        else:
            contributions.append(1.0)

    # 归一化贡献值
    total = sum(contributions)
    if total == 0:
        contributions = [1.0] * n
        total = n

    normalized = [c / total for c in contributions]

    # 构建支付矩阵（行玩家 vs 列玩家）
    # 行玩家获得份额 = row_share, 列玩家获得份额 = col_share
    # 剩余部分由其他玩家按比例分配

    row_payoff = np.zeros((n, n))
    col_payoff = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                # 同一人，支付为 0
                row_payoff[i, j] = 0
                col_payoff[i, j] = 0
            else:
                # 行玩家份额 = 其贡献比例
                # 列玩家份额 = 其贡献比例
                row_payoff[i, j] = normalized[i] * bonus_total
                col_payoff[i, j] = normalized[j] * bonus_total

    return row_payoff, col_payoff


def build_coalition_payoff_matrix(
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> np.ndarray:
    """
    构建联盟博弈支付矩阵

    用于计算夏普利值时的联盟价值。

    Args:
        members: 成员列表
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        支付矩阵
    """
    n = len(members)

    # 获取贡献值
    contributions = []
    for m in members:
        if hasattr(m, contribution_key):
            contributions.append(getattr(m, contribution_key))
        elif isinstance(m, dict):
            contributions.append(m.get(contribution_key, 1.0))
        else:
            contributions.append(1.0)

    total = sum(contributions)
    if total == 0:
        contributions = [1.0] * n
        total = n

    # 计算每个联盟的价值
    payoff_matrix = np.zeros((2 ** n, 2 ** n))

    for mask_i in range(2 ** n):
        for mask_j in range(2 ** n):
            if mask_i & mask_j:  # 有交集的联盟
                coalition_i = sum(1 for bit in range(n) if mask_i & (1 << bit))
                coalition_j = sum(1 for bit in range(n) if mask_j & (1 << bit))

                # 联盟 i 的价值
                value_i = sum(contributions[bit] for bit in range(n) if mask_i & (1 << bit))
                # 联盟 j 的价值
                value_j = sum(contributions[bit] for bit in range(n) if mask_j & (1 << bit))

                payoff_matrix[mask_i, mask_j] = value_i - value_j

    return payoff_matrix


def nash_equilibrium(
    payoff_matrix: Tuple[np.ndarray, np.ndarray],
    epsilon: float = 0.0001,
    max_iterations: int = 1000
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    计算纳什均衡

    使用 nashpy 的 Lemke-Howson 算法或序列求解。

    Args:
        payoff_matrix: (row_payoff, col_payoff) 支付矩阵对
        epsilon: 收敛阈值
        max_iterations: 最大迭代次数

    Returns:
        (row_strategy, col_strategy) 混合策略均衡，或 None 如果找不到
    """
    row_payoff, col_payoff = payoff_matrix

    try:
        # 创建博弈对象
        game = nash.Game(row_payoff, col_payoff)

        # 尝试获取纯策略均衡
        pure_equilibria = list(game.pure_equilibria())
        if pure_equilibria:
            eq = pure_equilibria[0]
            return (eq[0], eq[1])

        # 尝试获取混合策略均衡
        mixed_equilibria = list(game.mixed_equilibria())
        if mixed_equilibria:
            eq = mixed_equilibria[0]
            return (eq[0], eq[1])

        # 使用支持度枚举寻找均衡
        support_enumeration = list(game.support_enumeration())
        if support_enumeration:
            return (support_enumeration[0][0], support_enumeration[0][1])

        return None

    except Exception as e:
        # 如果 nashpy 方法失败，使用序列求解作为后备
        return sequential_nash_solver(row_payoff, col_payoff, epsilon, max_iterations)


def sequential_nash_solver(
    row_payoff: np.ndarray,
    col_payoff: np.ndarray,
    epsilon: float = 0.0001,
    max_iterations: int = 1000
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    顺序求解器作为 nashpy 的后备方法

    使用固定点迭代求解混合策略均衡。

    Args:
        row_payoff: 行玩家支付矩阵
        col_payoff: 列玩家支付矩阵
        epsilon: 收敛阈值
        max_iterations: 最大迭代次数

    Returns:
        (row_strategy, col_strategy) 或 None
    """
    m, n = row_payoff.shape

    # 初始化均匀策略
    row_strategy = np.ones(m) / m
    col_strategy = np.ones(n) / n

    for iteration in range(max_iterations):
        # 计算最佳响应
        row_best_response = best_response(row_payoff, col_strategy)
        col_best_response = best_response(col_payoff.T, row_strategy)

        # 更新策略（平滑化）
        new_row_strategy = row_strategy * 0.9 + row_best_response * 0.1
        new_col_strategy = col_strategy * 0.9 + col_best_response * 0.1

        # 归一化
        new_row_strategy = new_row_strategy / (np.sum(new_row_strategy) + 1e-10)
        new_col_strategy = new_col_strategy / (np.sum(new_col_strategy) + 1e-10)

        # 检查收敛
        row_diff = np.max(np.abs(new_row_strategy - row_strategy))
        col_diff = np.max(np.abs(new_col_strategy - col_strategy))

        row_strategy = new_row_strategy
        col_strategy = new_col_strategy

        if row_diff < epsilon and col_diff < epsilon:
            return (row_strategy, col_strategy)

    # 返回最后策略（即使未完全收敛）
    return (row_strategy, col_strategy)


def best_response(payoff: np.ndarray, opponent_strategy: np.ndarray) -> np.ndarray:
    """
    计算最佳响应策略

    Args:
        payoff: 支付矩阵
        opponent_strategy: 对手策略概率分布

    Returns:
        最佳响应策略
    """
    expected_payoffs = payoff @ opponent_strategy
    max_payoff = np.max(expected_payoffs)

    # 混合最佳响应：随机选择所有最大化行动
    best_actions = (expected_payoffs >= max_payoff - 1e-10).astype(float)
    return best_actions / (np.sum(best_actions) + 1e-10)


def find_stable_distribution(
    equilibrium: Tuple[np.ndarray, np.ndarray],
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> Dict[str, float]:
    """
    根据均衡策略计算稳定分配方案

    Args:
        equilibrium: (row_strategy, col_strategy) 混合策略均衡
        members: 成员列表
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        各成员的分配金额字典
    """
    row_strategy, col_strategy = equilibrium

    # 获取贡献值
    contributions = []
    for m in members:
        if hasattr(m, contribution_key):
            contributions.append(getattr(m, contribution_key))
        elif isinstance(m, dict):
            contributions.append(m.get(contribution_key, 1.0))
        else:
            contributions.append(1.0)

    n = len(members)
    total_contribution = sum(contributions)
    if total_contribution == 0:
        contributions = [1.0] * n
        total_contribution = n

    # 方法1：基于 Shapley 值的分配（博弈论标准方法）
    shapley_allocation = compute_shapley_allocation(members, bonus_total, contribution_key)

    # 方法2：基于混合策略期望收益的分配
    expected_gains = []
    for i, member in enumerate(members):
        # 期望获得份额 = 策略概率 * 贡献比例
        expected_share = (row_strategy[i] + col_strategy[i]) / 2
        expected_gains.append(expected_share)

    # 归一化
    total_gain = sum(expected_gains)
    if total_gain > 0:
        expected_gains = [g / total_gain for g in expected_gains]

    # 混合分配：60% Shapley + 40% 均衡权重
    distribution = {}
    for i, member in enumerate(members):
        name = member.name if hasattr(member, "name") else str(i)
        shapley_share = shapley_allocation.get(name, 0)
        equilibrium_share = expected_gains[i] * bonus_total

        # 组合分配
        distribution[name] = 0.6 * shapley_share + 0.4 * equilibrium_share

    # 确保总和等于奖金总额
    total_distributed = sum(distribution.values())
    if total_distributed > 0:
        scale_factor = bonus_total / total_distributed
        distribution = {k: v * scale_factor for k, v in distribution.items()}

    return distribution


def compute_shapley_allocation(
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> Dict[str, float]:
    """
    使用夏普利值计算公平分配

    Args:
        members: 成员列表
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        各成员的分配金额字典
    """
    n = len(members)
    if n == 0:
        return {}

    # 获取贡献值
    contributions = []
    member_names = []
    for m in members:
        name = m.name if hasattr(m, "name") else str(len(member_names))
        member_names.append(name)
        if hasattr(m, contribution_key):
            contributions.append(getattr(m, contribution_key))
        elif isinstance(m, dict):
            contributions.append(m.get(contribution_key, 1.0))
        else:
            contributions.append(1.0)

    # 联盟价值函数：联盟价值 = 联盟内成员贡献之和
    def coalition_value(coalition_indices: List[int]) -> float:
        return sum(contributions[idx] for idx in coalition_indices)

    # 计算每个玩家的夏普利值
    shapley_values = {name: 0.0 for name in member_names}

    for i, player in enumerate(member_names):
        # 遍历所有不包含玩家 i 的联盟 S
        for mask in range(1 << n):
            if not (mask & (1 << i)):  # 联盟不包含玩家 i
                coalition = [bit for bit in range(n) if mask & (1 << bit)]
                s_size = len(coalition)

                # 联盟 S 的价值
                value_without = coalition_value(coalition)

                # 联盟 S ∪ {i} 的价值
                coalition_with_i = coalition + [i]
                value_with = coalition_value(coalition_with_i)

                # 边际贡献
                marginal_contribution = value_with - value_without

                # 权重: (|S|)! * (n - |S| - 1)! / n!
                weight = factorial(s_size) * factorial(n - s_size - 1) / factorial(n)

                shapley_values[player] += weight * marginal_contribution

    # 归一化为奖金总额
    total_shapley = sum(shapley_values.values())
    if total_shapley > 0:
        distribution = {k: (v / total_shapley) * bonus_total for k, v in shapley_values.items()}
    else:
        distribution = {name: bonus_total / n for name in member_names}

    return distribution


def factorial(n: int) -> float:
    """计算阶乘"""
    if n <= 1:
        return 1.0
    result = 1.0
    for i in range(2, n + 1):
        result *= i
    return result


def compute_mixed_equilibrium(
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> Optional[GameResult]:
    """
    计算混合策略均衡（当纯策略不存在时）

    Args:
        members: 成员列表
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        GameResult 对象或 None
    """
    if len(members) != 2:
        # 对于多于 2 人的情况，使用 Shapley 近似
        allocation = compute_shapley_allocation(members, bonus_total, contribution_key)

        # 构建虚拟均衡
        n = len(members)
        uniform_strategy = np.ones(n) / n

        return GameResult(
            equilibrium=(uniform_strategy, uniform_strategy),
            distribution=allocation,
            utilities=np.zeros((n, n))
        )

    try:
        payoff_matrix = build_payoff_matrix(members, bonus_total, contribution_key)
        eq = nash_equilibrium(payoff_matrix)

        if eq is None:
            # 使用顺序求解器
            row_payoff, col_payoff = payoff_matrix
            eq = sequential_nash_solver(row_payoff, col_payoff)

        distribution = find_stable_distribution(eq, members, bonus_total, contribution_key)

        row_payoff, col_payoff = payoff_matrix

        return GameResult(
            equilibrium=eq,
            distribution=distribution,
            utilities=row_payoff
        )

    except Exception as e:
        # 回退到 Shapley 分配
        allocation = compute_shapley_allocation(members, bonus_total, contribution_key)
        n = len(members)
        uniform_strategy = np.ones(n) / n

        return GameResult(
            equilibrium=(uniform_strategy, uniform_strategy),
            distribution=allocation,
            utilities=np.zeros((n, n))
        )


def analyze_game_stability(
    distribution: Dict[str, float],
    members: List[Any],
    bonus_total: float,
    contribution_key: str = "contribution_score"
) -> Dict[str, Any]:
    """
    分析分配方案的稳定性

    Args:
        distribution: 分配方案
        members: 成员列表
        bonus_total: 奖金总额
        contribution_key: 用于计算贡献的属性名

    Returns:
        稳定性分析结果
    """
    # 计算各成员的满意度（实际分配 vs 期望分配）
    contributions = []
    for m in members:
        if hasattr(m, contribution_key):
            contributions.append(getattr(m, contribution_key))
        elif isinstance(m, dict):
            contributions.append(m.get(contribution_key, 1.0))
        else:
            contributions.append(1.0)

    total_contribution = sum(contributions)
    if total_contribution == 0:
        total_contribution = len(contributions)

    expected_shares = {m.name if hasattr(m, "name") else str(i): (c / total_contribution) * bonus_total
                       for i, (m, c) in enumerate(zip(members, contributions))}

    # 计算偏差
    deviations = {}
    for name in distribution:
        expected = expected_shares.get(name, 0)
        actual = distribution.get(name, 0)
        deviation = (actual - expected) / (expected + 1e-10)
        deviations[name] = deviation

    # 判断稳定性
    max_absolute_deviation = max(abs(d) for d in deviations.values())
    is_stable = max_absolute_deviation < 0.2  # 20% 以内认为稳定

    return {
        "is_stable": is_stable,
        "deviations": deviations,
        "max_deviation": max_absolute_deviation,
        "stability_score": max(0, 100 - max_absolute_deviation * 100)
    }


if __name__ == "__main__":
    # 简单测试
    from src.data_models import Employee, Position

    print("=== 博弈论引擎测试 ===")

    # 创建测试成员
    members = [
        Employee("张三", Position.NURSE, 5, 1.2, 0.3, 1.0),
        Employee("李四", Position.DOCTOR, 8, 1.5, 0.2, 1.5),
        Employee("王五", Position.NURSE, 3, 1.0, 0.4, 0.8),
    ]

    bonus_total = 10000.0

    # 测试支付矩阵构建
    print("\n1. 构建支付矩阵测试")
    payoff_matrix = build_payoff_matrix(members, bonus_total)
    print(f"   行支付矩阵:\n{payoff_matrix[0]}")
    print(f"   列支付矩阵:\n{payoff_matrix[1]}")

    # 测试纳什均衡计算
    print("\n2. 纳什均衡计算测试")
    eq = nash_equilibrium(payoff_matrix)
    if eq is not None:
        print(f"   行策略: {eq[0]}")
        print(f"   列策略: {eq[1]}")
    else:
        print("   未找到纯策略均衡，使用顺序求解器")
        eq = sequential_nash_solver(payoff_matrix[0], payoff_matrix[1])
        print(f"   行策略: {eq[0]}")
        print(f"   列策略: {eq[1]}")

    # 测试稳定分配
    print("\n3. 稳定分配方案测试")
    if eq is not None:
        distribution = find_stable_distribution(eq, members, bonus_total)
        print(f"   分配方案: {distribution}")

    # 测试混合均衡
    print("\n4. 混合策略均衡测试")
    result = compute_mixed_equilibrium(members, bonus_total)
    if result is not None:
        print(f"   均衡策略: row={result.equilibrium[0]}, col={result.equilibrium[1]}")
        print(f"   分配方案: {result.distribution}")

    # 测试稳定性分析
    print("\n5. 稳定性分析测试")
    if result is not None:
        stability = analyze_game_stability(result.distribution, members, bonus_total)
        print(f"   稳定性: {stability['is_stable']}")
        print(f"   稳定性得分: {stability['stability_score']:.2f}")
        print(f"   各成员偏差: {stability['deviations']}")

    print("\n=== 测试完成 ===")
