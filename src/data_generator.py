"""
模拟数据生成器

创建科室成员模拟数据生成器，支持生成不同规模的科室数据（5-20人），
用于无真实数据时的演示和测试。
"""

import random
import sys
import os
from typing import List, Dict, Tuple

# 添加 src 目录到路径以支持直接运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_models import Employee, Department, Position


# 中文姓名库
SURNAMES = [
    "王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴",
    "徐", "孙", "胡", "朱", "高", "林", "何", "郭", "马", "罗",
    "梁", "宋", "郑", "谢", "韩", "唐", "冯", "于", "董", "萧",
]

GIVEN_NAMES = [
    "伟", "芳", "娜", "秀英", "敏", "静", "丽", "强", "磊", "军",
    "洋", "勇", "艳", "杰", "涛", "明", "超", "秀兰", "霞", "平",
    "刚", "桂英", "芬", "玲", "建国", "建华", "志强", "志明", "海", "峰",
]


def generate_name() -> str:
    """随机生成中文姓名"""
    surname = random.choice(SURNAMES)
    given_name = random.choice(GIVEN_NAMES)
    return surname + given_name


def generate_department_members(
    n: int,
    position_distribution: Dict[Position, float] = None
) -> List[Employee]:
    """
    生成指定数量的科室成员模拟数据

    Args:
        n: 成员数量（5-20）
        position_distribution: 岗位分布概率，默认为护理岗为主

    Returns:
        员工列表
    """
    if n < 5 or n > 20:
        raise ValueError("成员数量必须在 5-20 之间")

    # 默认岗位分布：护士60%，医生20%，技术员10%，行政5%，其他5%
    if position_distribution is None:
        position_distribution = {
            Position.NURSE: 0.60,
            Position.DOCTOR: 0.20,
            Position.TECHNICIAN: 0.10,
            Position.ADMIN: 0.05,
            Position.OTHER: 0.05,
        }

    # 确保概率之和为1
    total_prob = sum(position_distribution.values())
    if abs(total_prob - 1.0) > 0.001:
        raise ValueError("岗位分布概率之和必须为1")

    members = []
    used_names = set()

    for _ in range(n):
        # 生成唯一姓名
        name = generate_name()
        while name in used_names:
            name = generate_name()
        used_names.add(name)

        # 根据分布随机选择岗位
        position = _sample_position(position_distribution)

        # 生成年资（1-30年，服从正态分布）
        seniority = max(1, min(30, int(random.gauss(10, 6))))

        # 生成贡献系数（0.5-2.0，服从正态分布，均值1.0）
        contribution = max(0.5, min(2.0, random.gauss(1.0, 0.3)))

        # 生成夜班占比（护士和技术员较高）
        if position == Position.NURSE:
            night_shift_ratio = random.uniform(0.1, 0.5)
        elif position == Position.TECHNICIAN:
            night_shift_ratio = random.uniform(0.0, 0.3)
        else:
            night_shift_ratio = random.uniform(0.0, 0.1)

        # 生成技术难度系数
        if position == Position.DOCTOR:
            technical_difficulty = random.uniform(1.2, 2.0)
        elif position == Position.NURSE:
            technical_difficulty = random.uniform(0.8, 1.5)
        elif position == Position.TECHNICIAN:
            technical_difficulty = random.uniform(1.0, 1.8)
        else:
            technical_difficulty = random.uniform(0.5, 1.2)

        member = Employee(
            name=name,
            position=position,
            seniority=seniority,
            contribution_score=round(contribution, 2),
            night_shift_ratio=round(night_shift_ratio, 2),
            technical_difficulty=round(technical_difficulty, 2),
        )
        members.append(member)

    return members


def _sample_position(distribution: Dict[Position, float]) -> Position:
    """根据概率分布随机采样岗位"""
    r = random.random()
    cumulative = 0.0
    for position, prob in distribution.items():
        cumulative += prob
        if r <= cumulative:
            return position
    return Position.OTHER


def generate_bonus_total(base_salary: float, total_contribution: float) -> float:
    """
    根据基本工资和总贡献系数计算奖金总额

    Args:
        base_salary: 基本工资（元）
        total_contribution: 贡献系数总和

    Returns:
        奖金总额
    """
    if base_salary <= 0:
        raise ValueError("基本工资必须大于0")
    if total_contribution <= 0:
        raise ValueError("总贡献系数必须大于0")

    # 奖金 = 基本工资 * 人均系数 * 调节因子
    # 调节因子约在 0.8-1.2 之间随机
    adjustment = random.uniform(0.8, 1.2)
    bonus_total = base_salary * total_contribution * adjustment
    return round(bonus_total, 2)


def generate_department(
    name: str,
    n: int,
    base_salary: float = 5000,
    position_distribution: Dict[Position, float] = None
) -> Department:
    """
    生成完整的科室模拟数据

    Args:
        name: 科室名称
        n: 成员数量
        base_salary: 基本工资
        position_distribution: 岗位分布

    Returns:
        科室对象
    """
    members = generate_department_members(n, position_distribution)
    total_contribution = sum(m.contribution_score for m in members)
    bonus_total = generate_bonus_total(base_salary, total_contribution)

    return Department(
        name=name,
        bonus_total=bonus_total,
        members=members,
    )


def generate_sample_department_5() -> Department:
    """生成5人科室示例数据"""
    return generate_department("内科五区", 5, base_salary=5000)


def generate_sample_department_10() -> Department:
    """生成10人科室示例数据"""
    return generate_department("外科十区", 10, base_salary=6000)


def generate_sample_department_15() -> Department:
    """生成15人科室示例数据"""
    return generate_department("急诊科", 15, base_salary=5500)


def save_department_to_csv(department: Department, file_path: str) -> None:
    """保存科室数据到 CSV 文件"""
    import csv
    import os

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)

        # 写入表头和科室信息
        writer.writerow([
            "department_name", "bonus_total",
            "name", "position", "seniority", "contribution_score",
            "night_shift_ratio", "technical_difficulty"
        ])
        writer.writerow([
            department.name, department.bonus_total,
            "", "", "", "", "", ""
        ])

        # 写入成员数据
        for member in department.members:
            writer.writerow([
                "", "",
                member.name,
                member.position.value,
                member.seniority,
                member.contribution_score,
                member.night_shift_ratio,
                member.technical_difficulty,
            ])


if __name__ == "__main__":
    # 生成示例数据
    dept_5 = generate_sample_department_5()
    dept_10 = generate_sample_department_10()
    dept_15 = generate_sample_department_15()

    # 保存到 data 目录
    base_dir = "data"
    save_department_to_csv(dept_5, f"{base_dir}/sample_department_5.csv")
    save_department_to_csv(dept_10, f"{base_dir}/sample_department_10.csv")
    save_department_to_csv(dept_15, f"{base_dir}/sample_department_15.csv")

    print(f"已生成示例数据：")
    print(f"  - {dept_5.name}: {dept_5.member_count}人, 奖金总额 {dept_5.bonus_total}元")
    print(f"  - {dept_10.name}: {dept_10.member_count}人, 奖金总额 {dept_10.bonus_total}元")
    print(f"  - {dept_15.name}: {dept_15.member_count}人, 奖金总额 {dept_15.bonus_total}元")