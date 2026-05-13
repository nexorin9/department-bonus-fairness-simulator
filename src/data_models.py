"""
数据模型：员工与贡献系数

定义员工数据类 Employee 和贡献系数结构，支持从 CSV/JSON 导入科室成员数据。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
import csv
import json
import os


class Position(Enum):
    """岗位类型"""
    NURSE = "护士"
    DOCTOR = "医生"
    TECHNICIAN = "技术员"
    ADMIN = "行政"
    OTHER = "其他"


@dataclass
class Employee:
    """员工数据类"""
    name: str
    position: Position
    seniority: int  # 年资（年）
    contribution_score: float  # 贡献系数（0.5-2.0）
    night_shift_ratio: float = 0.0  # 夜班占比（0.0-1.0）
    technical_difficulty: float = 1.0  # 技术难度系数（0.5-2.0）

    def __post_init__(self):
        """参数校验"""
        if not self.name:
            raise ValueError("员工姓名不能为空")
        if not isinstance(self.seniority, int) or self.seniority < 0:
            raise ValueError("年资必须是 >= 0 的整数")
        if not 0.5 <= self.contribution_score <= 2.0:
            raise ValueError("贡献系数必须在 0.5-2.0 范围内")
        if not 0.0 <= self.night_shift_ratio <= 1.0:
            raise ValueError("夜班占比必须在 0.0-1.0 范围内")
        if not 0.5 <= self.technical_difficulty <= 2.0:
            raise ValueError("技术难度系数必须在 0.5-2.0 范围内")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "position": self.position.value,
            "seniority": self.seniority,
            "contribution_score": self.contribution_score,
            "night_shift_ratio": self.night_shift_ratio,
            "technical_difficulty": self.technical_difficulty,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Employee":
        """从字典创建"""
        position_str = data.get("position", "其他")
        try:
            position = Position(position_str)
        except ValueError:
            position = Position.OTHER

        return cls(
            name=data["name"],
            position=position,
            seniority=int(data.get("seniority", 0)),
            contribution_score=float(data.get("contribution_score", 1.0)),
            night_shift_ratio=float(data.get("night_shift_ratio", 0.0)),
            technical_difficulty=float(data.get("technical_difficulty", 1.0)),
        )


@dataclass
class Department:
    """科室数据类"""
    name: str
    bonus_total: float  # 奖金总额（元）
    members: List[Employee] = field(default_factory=list)

    def __post_init__(self):
        """参数校验"""
        if not self.name:
            raise ValueError("科室名称不能为空")
        if self.bonus_total < 0:
            raise ValueError("奖金总额不能为负数")
        if not self.members:
            raise ValueError("科室成员不能为空")

    @property
    def total_seniority(self) -> int:
        """年资总和"""
        return sum(m.seniority for m in self.members)

    @property
    def total_contribution(self) -> float:
        """贡献系数总和"""
        return sum(m.contribution_score for m in self.members)

    @property
    def member_count(self) -> int:
        """成员数量"""
        return len(self.members)

    def add_member(self, employee: Employee) -> None:
        """添加成员"""
        self.members.append(employee)

    def get_member(self, name: str) -> Optional[Employee]:
        """根据姓名获取成员"""
        for member in self.members:
            if member.name == name:
                return member
        return None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "bonus_total": self.bonus_total,
            "members": [m.to_dict() for m in self.members],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Department":
        """从字典创建"""
        return cls(
            name=data["name"],
            bonus_total=float(data["bonus_total"]),
            members=[Employee.from_dict(m) for m in data.get("members", [])],
        )


def load_employees_from_csv(file_path: str) -> List[Employee]:
    """从 CSV 文件加载员工数据"""
    employees = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            employees.append(Employee.from_dict(row))
    return employees


def load_department_from_csv(file_path: str) -> Department:
    """从 CSV 文件加载科室数据"""
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("CSV 文件为空")

    # 从第一行获取科室名称和奖金总额
    header = rows[0]
    dept_name = header.get("department_name", "未命名科室")
    bonus_total = float(header.get("bonus_total", 0))

    # 从后续行获取员工数据
    members = []
    for row in rows[1:]:
        if row.get("name"):
            members.append(Employee.from_dict(row))

    return Department(name=dept_name, bonus_total=bonus_total, members=members)


def load_department_from_json(file_path: str) -> Department:
    """从 JSON 文件加载科室数据"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Department.from_dict(data)


def save_department_to_json(department: Department, file_path: str) -> None:
    """保存科室数据到 JSON 文件"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(department.to_dict(), f, ensure_ascii=False, indent=2)
