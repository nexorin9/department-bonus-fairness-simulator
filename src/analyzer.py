"""
主分析流程整合

整合所有引擎，实现从输入到输出的完整分析流程。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Optional
from typing_extensions import TypedDict

from .data_models import Department, Employee
from .fairness_engine import (
    gini_coefficient,
    equality_score,
    equity_score,
    fairness_score,
    shapley_value,
    build_coalition_values,
    lorenz_curve,
)
from .distribution_generator import (
    generate_all_schemes,
    compare_schemes,
    rank_schemes,
    weighted_distribution,
)
from .satisfaction_predictor import (
    predict_satisfaction,
    complaint_risk_score,
    high_risk_members,
)
from .game_theory_engine import (
    build_payoff_matrix,
    nash_equilibrium,
    find_stable_distribution,
)


class SchemeMetrics(TypedDict):
    """单个方案的指标"""
    distribution: Dict[str, float]
    gini: float
    equality: float
    equity: float
    fairness_score: float
    min: float
    max: float
    mean: float
    std: float


class RiskAssessment(TypedDict):
    """风险评估结果"""
    member_name: str
    risk_score: float
    expected: float
    actual: float
    risk_level: str  # "high", "medium", "low"


@dataclass
class AnalysisResult:
    """分析结果数据类"""
    department: Department
    schemes: Dict[str, Dict[str, float]]  # 方案名称 -> 分配结果
    scheme_metrics: Dict[str, SchemeMetrics]
    ranked_schemes: List[Tuple[str, float]]
    best_scheme: str
    risk_assessments: List[RiskAssessment]
    high_risk_count: int
    gini_values: Dict[str, float]
    equality_values: Dict[str, float]
    equity_values: Dict[str, float]

    def get_scheme_summary(self, scheme_name: str) -> Dict[str, Any]:
        """获取指定方案的摘要"""
        if scheme_name not in self.scheme_metrics:
            return {}
        return self.scheme_metrics[scheme_name]

    def get_best_scheme_recommendation(self) -> Dict[str, Any]:
        """获取最优方案建议"""
        if self.best_scheme not in self.scheme_metrics:
            return {}
        return {
            "scheme_name": self.best_scheme,
            "metrics": self.scheme_metrics[self.best_scheme],
            "distribution": self.schemes.get(self.best_scheme, {}),
            "high_risk_count": self.high_risk_count if self.best_scheme == self.best_scheme else 0,
        }


def analyze_department(
    department: Department,
    schemes: Dict[str, Dict[str, float]] = None
) -> AnalysisResult:
    """
    分析科室奖金分配方案

    Args:
        department: 科室数据
        schemes: 可选的预定义方案，若为 None 则自动生成所有标准方案

    Returns:
        AnalysisResult: 分析结果
    """
    # 如果没有提供方案，生成所有标准方案
    if schemes is None:
        schemes = generate_all_schemes(department.bonus_total, department.members)

    # 计算各方案的指标
    scheme_metrics: Dict[str, SchemeMetrics] = {}

    # 计算 Shapley 值（用于公平感评分）
    contributions = {m.name: m.contribution_score for m in department.members}
    values = build_coalition_values(list(contributions.keys()), contributions)
    shapley_values = shapley_value(list(contributions.keys()), values)

    # 获取博弈论均衡
    payoff_matrix = build_payoff_matrix(department.members, department.bonus_total)
    try:
        equilibrium = nash_equilibrium(payoff_matrix)
        stable_dist = find_stable_distribution(equilibrium)
    except Exception:
        stable_dist = None

    # 计算每个方案的指标
    for scheme_name, distribution in schemes.items():
        values_list = list(distribution.values())

        if not values_list:
            continue

        # 计算基尼系数
        gini = gini_coefficient(values_list)

        # 计算平等度
        equality = equality_score(values_list)

        # 计算公平度
        equity = equity_score(values_list)

        # 计算公平感评分（与 Shapley 值对比）
        fairness = fairness_score(shapley_values, distribution)

        # 导入 numpy 计算统计值
        import numpy as np
        arr = np.array(values_list)

        scheme_metrics[scheme_name] = SchemeMetrics(
            distribution=distribution,
            gini=gini,
            equality=equality,
            equity=equity,
            fairness_score=fairness,
            min=float(np.min(arr)),
            max=float(np.max(arr)),
            mean=float(np.mean(arr)),
            std=float(np.std(arr)),
        )

    # 按平等度排名
    ranked_schemes = rank_schemes(scheme_metrics, "equality")

    # 选择最佳方案（平等度最高的）
    best_scheme = ranked_schemes[0][0] if ranked_schemes else "平均分配"

    # 风险评估
    risk_assessments: List[RiskAssessment] = []
    high_risk_count = 0

    for member in department.members:
        expected = shapley_values.get(member.name, 0)
        actual = schemes[best_scheme].get(member.name, 0)

        satisfaction = predict_satisfaction(member, actual, expected)
        # 抱怨风险 = 100 - 满意度（当实际 < 期望时）
        if actual < expected:
            deficit_ratio = (expected - actual) / expected if expected > 0 else 0
            risk_score = min(100.0, 50.0 + 50.0 * (deficit_ratio ** 0.7))
        else:
            surplus_ratio = (actual - expected) / expected if expected > 0 else 0
            risk_score = max(0.0, 30.0 * (surplus_ratio ** 1.5))

        risk_level = "high" if risk_score > 70 else "medium" if risk_score > 40 else "low"

        if risk_level == "high":
            high_risk_count += 1

        risk_assessments.append(RiskAssessment(
            member_name=member.name,
            risk_score=risk_score,
            expected=expected,
            actual=actual,
            risk_level=risk_level,
        ))

    # 提取各维度的值
    gini_values = {name: m["gini"] for name, m in scheme_metrics.items()}
    equality_values = {name: m["equality"] for name, m in scheme_metrics.items()}
    equity_values = {name: m["equity"] for name, m in scheme_metrics.items()}

    return AnalysisResult(
        department=department,
        schemes=schemes,
        scheme_metrics=scheme_metrics,
        ranked_schemes=ranked_schemes,
        best_scheme=best_scheme,
        risk_assessments=risk_assessments,
        high_risk_count=high_risk_count,
        gini_values=gini_values,
        equality_values=equality_values,
        equity_values=equity_values,
    )


def generate_recommendations(result: AnalysisResult) -> Dict[str, Any]:
    """
    生成最优方案建议

    Args:
        result: 分析结果

    Returns:
        包含建议的字典
    """
    best_scheme = result.best_scheme
    best_metrics = result.scheme_metrics.get(best_scheme, {})

    recommendations = {
        "recommended_scheme": best_scheme,
        "reason": [],
        "metrics": {},
        "warnings": [],
        "next_steps": [],
    }

    # 生成推荐理由
    if best_metrics:
        gini = best_metrics.get("gini", 0)
        equality = best_metrics.get("equality", 0)
        equity = best_metrics.get("equity", 0)

        if gini < 0.2:
            recommendations["reason"].append("基尼系数较低（{:.2f}），分配较为平等".format(gini))
        elif gini > 0.4:
            recommendations["reason"].append("基尼系数较高（{:.2f}），存在分配不均".format(gini))

        if equality > 80:
            recommendations["reason"].append("平等度评分高（{:.1f}分），差异较小".format(equality))

        if result.high_risk_count > 0:
            recommendations["warnings"].append(
                "有 {} 位成员抱怨风险较高，需关注".format(result.high_risk_count)
            )

    # 建议的下一步
    recommendations["next_steps"] = [
        "查看详细方案对比",
        "调整权重后重新分析",
        "与高风险成员沟通",
    ]

    # 添加指标摘要
    recommendations["metrics"] = {
        "基尼系数": gini_values.get(best_scheme, 0) if 'gini_values' in dir() else best_metrics.get("gini", 0),
        "平等度": best_metrics.get("equality", 0),
        "公平度": best_metrics.get("equity", 0),
        "公平感评分": best_metrics.get("fairness_score", 0),
    }

    return recommendations


def analyze_with_custom_weights(
    department: Department,
    weights: Dict[str, float]
) -> AnalysisResult:
    """
    使用自定义权重分析科室奖金分配

    Args:
        department: 科室数据
        weights: 权重字典

    Returns:
        AnalysisResult: 分析结果
    """
    from .distribution_generator import weighted_distribution

    # 生成自定义权重方案
    custom_distribution = weighted_distribution(
        department.bonus_total,
        department.members,
        weights
    )

    schemes = generate_all_schemes(department.bonus_total, department.members)
    schemes["自定义权重"] = custom_distribution

    return analyze_department(department, schemes)


def compare_specific_schemes(
    department: Department,
    scheme_names: List[str]
) -> AnalysisResult:
    """
    对比指定的几个方案

    Args:
        department: 科室数据
        scheme_names: 要对比的方案名称列表

    Returns:
        AnalysisResult: 分析结果
    """
    all_schemes = generate_all_schemes(department.bonus_total, department.members)

    # 筛选指定的方案
    selected_schemes = {
        name: all_schemes[name]
        for name in scheme_names
        if name in all_schemes
    }

    return analyze_department(department, selected_schemes)


if __name__ == "__main__":
    # 简单测试
    print("=== 主分析流程测试 ===")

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

    print(f"\n科室: {dept.name}")
    print(f"奖金总额: {dept.bonus_total} 元")
    print(f"成员数量: {dept.member_count} 人")

    # 运行分析
    result = analyze_department(dept)

    print(f"\n最佳方案: {result.best_scheme}")
    print(f"高风险成员数: {result.high_risk_count}")

    print("\n方案排名（按平等度）:")
    for i, (name, score) in enumerate(result.ranked_schemes, 1):
        print(f"  {i}. {name}: {score:.2f}")

    print("\n推荐建议:")
    recs = generate_recommendations(result)
    for reason in recs["reason"]:
        print(f"  - {reason}")
    for warning in recs["warnings"]:
        print(f"  ⚠️ {warning}")

    print("\n=== 测试完成 ===")


def analyze_multiple_departments(
    departments: List[Department],
    scheme_names: List[str] = None,
    custom_weights: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    分析多个科室的奖金分配情况

    Args:
        departments: 科室列表
        scheme_names: 可选的指定方案名称列表，若为 None 则分析所有标准方案
        custom_weights: 可选的自定义权重字典

    Returns:
        包含多科室分析结果的字典
    """
    results = {}

    for dept in departments:
        # 生成或筛选方案
        all_schemes = generate_all_schemes(dept.bonus_total, dept.members)

        # 添加自定义权重方案
        if custom_weights:
            all_schemes["自定义权重"] = weighted_distribution(
                dept.bonus_total, dept.members, custom_weights
            )

        if scheme_names:
            schemes = {name: all_schemes[name] for name in scheme_names if name in all_schemes}
        else:
            schemes = all_schemes

        # 运行分析
        result = analyze_department(dept, schemes)
        results[dept.name] = {
            "result": result,
            "department": dept,
            "member_count": dept.member_count,
            "bonus_total": dept.bonus_total,
        }

    return results


def cross_department_comparison(
    departments: List[Department],
    scheme_names: List[str] = None,
    custom_weights: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    横向对比多个科室的分配公平感

    Args:
        departments: 科室列表
        scheme_names: 可选的指定方案名称列表
        custom_weights: 可选的自定义权重字典

    Returns:
        包含横向对比结果的字典
    """
    # 先进行多科室分析
    multi_results = analyze_multiple_departments(departments, scheme_names, custom_weights)

    # 构建横向对比数据
    comparison = {
        "departments": [],
        "scheme_names": [],
        "gini_matrix": {},
        "equality_matrix": {},
        "equity_matrix": {},
        "fairness_matrix": {},
        "high_risk_matrix": {},
        "best_schemes": {},
    }

    # 收集所有方案名称
    all_scheme_names = set()
    for dept_name, data in multi_results.items():
        all_scheme_names.update(data["result"].scheme_metrics.keys())
    comparison["scheme_names"] = sorted(list(all_scheme_names))

    # 填充各科室数据
    for dept_name, data in multi_results.items():
        dept_info = {
            "name": dept_name,
            "member_count": data["member_count"],
            "bonus_total": data["bonus_total"],
        }
        comparison["departments"].append(dept_info)

        # 提取各方案指标
        for scheme_name in comparison["scheme_names"]:
            if scheme_name not in comparison["gini_matrix"]:
                comparison["gini_matrix"][scheme_name] = {}
                comparison["equality_matrix"][scheme_name] = {}
                comparison["equity_matrix"][scheme_name] = {}
                comparison["fairness_matrix"][scheme_name] = {}
                comparison["high_risk_matrix"][scheme_name] = {}

            metrics = data["result"].scheme_metrics.get(scheme_name, {})
            comparison["gini_matrix"][scheme_name][dept_name] = metrics.get("gini", 0.0)
            comparison["equality_matrix"][scheme_name][dept_name] = metrics.get("equality", 0.0)
            comparison["equity_matrix"][scheme_name][dept_name] = metrics.get("equity", 0.0)
            comparison["fairness_matrix"][scheme_name][dept_name] = metrics.get("fairness_score", 0.0)
            comparison["high_risk_matrix"][scheme_name][dept_name] = data["result"].high_risk_count

        comparison["best_schemes"][dept_name] = data["result"].best_scheme

    # 计算各方案的平均指标
    comparison["average_gini"] = {}
    comparison["average_equality"] = {}
    comparison["average_equity"] = {}
    comparison["average_fairness"] = {}

    for scheme_name in comparison["scheme_names"]:
        gini_values = list(comparison["gini_matrix"][scheme_name].values())
        equality_values = list(comparison["equality_matrix"][scheme_name].values())
        equity_values = list(comparison["equity_matrix"][scheme_name].values())
        fairness_values = list(comparison["fairness_matrix"][scheme_name].values())

        comparison["average_gini"][scheme_name] = sum(gini_values) / len(gini_values) if gini_values else 0.0
        comparison["average_equality"][scheme_name] = sum(equality_values) / len(equality_values) if equality_values else 0.0
        comparison["average_equity"][scheme_name] = sum(equity_values) / len(equity_values) if equity_values else 0.0
        comparison["average_fairness"][scheme_name] = sum(fairness_values) / len(fairness_values) if fairness_values else 0.0

    # 找出各指标最优方案
    def find_best_scheme(matrix, lower_is_better=False):
        scheme_averages = {}
        for scheme_name, dept_values in matrix.items():
            values = list(dept_values.values())
            scheme_averages[scheme_name] = sum(values) / len(values) if values else 0.0

        if lower_is_better:
            return min(scheme_averages.items(), key=lambda x: x[1])
        else:
            return max(scheme_averages.items(), key=lambda x: x[1])

    best_gini = find_best_scheme(comparison["gini_matrix"], lower_is_better=True)
    best_equality = find_best_scheme(comparison["equality_matrix"], lower_is_better=False)
    best_equity = find_best_scheme(comparison["equity_matrix"], lower_is_better=False)
    best_fairness = find_best_scheme(comparison["fairness_matrix"], lower_is_better=False)

    comparison["overall_best"] = {
        "gini": {"scheme": best_gini[0], "value": best_gini[1]},
        "equality": {"scheme": best_equality[0], "value": best_equality[1]},
        "equity": {"scheme": best_equity[0], "value": best_equity[1]},
        "fairness": {"scheme": best_fairness[0], "value": best_fairness[1]},
    }

    return comparison