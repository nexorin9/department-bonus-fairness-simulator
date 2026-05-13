"""
数据生成器单元测试
"""

import pytest
import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_generator import (
    generate_name,
    generate_department_members,
    generate_bonus_total,
    generate_department,
    generate_sample_department_5,
    generate_sample_department_10,
    generate_sample_department_15,
    save_department_to_csv,
    _sample_position,
)
from data_models import Position


class TestGenerateName:
    """测试姓名生成"""

    def test_generate_name_returns_chinese_name(self):
        """验证生成的是中文姓名"""
        name = generate_name()
        assert len(name) >= 2
        assert name[0] in [
            "王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴",
            "徐", "孙", "胡", "朱", "高", "林", "何", "郭", "马", "罗",
            "梁", "宋", "郑", "谢", "韩", "唐", "冯", "于", "董", "萧",
        ]

    def test_generate_name_uniqueness(self):
        """验证生成的姓名有一定随机性"""
        names = [generate_name() for _ in range(100)]
        # 至少应有一些重复（概率上）
        assert len(set(names)) < 100


class TestGenerateDepartmentMembers:
    """测试科室成员生成"""

    def test_generate_5_members(self):
        """验证生成5人科室"""
        members = generate_department_members(5)
        assert len(members) == 5
        for m in members:
            assert isinstance(m.name, str)
            assert m.seniority >= 1
            assert 0.5 <= m.contribution_score <= 2.0
            assert 0.0 <= m.night_shift_ratio <= 1.0
            assert 0.5 <= m.technical_difficulty <= 2.0

    def test_generate_10_members(self):
        """验证生成10人科室"""
        members = generate_department_members(10)
        assert len(members) == 10

    def test_generate_20_members(self):
        """验证生成20人科室"""
        members = generate_department_members(20)
        assert len(members) == 20

    def test_invalid_n_raises_error(self):
        """验证参数校验"""
        with pytest.raises(ValueError):
            generate_department_members(4)  # 小于5
        with pytest.raises(ValueError):
            generate_department_members(21)  # 大于20

    def test_custom_position_distribution(self):
        """验证自定义岗位分布"""
        dist = {Position.DOCTOR: 1.0}
        members = generate_department_members(5, position_distribution=dist)
        assert all(m.position == Position.DOCTOR for m in members)

    def test_invalid_distribution_raises_error(self):
        """验证无效分布会报错"""
        dist = {Position.DOCTOR: 0.5}  # 总和小于1
        with pytest.raises(ValueError):
            generate_department_members(5, dist)


class TestSamplePosition:
    """测试岗位采样"""

    def test_sample_position_returns_valid_position(self):
        """验证返回有效岗位"""
        dist = {Position.NURSE: 0.5, Position.DOCTOR: 0.5}
        for _ in range(100):
            pos = _sample_position(dist)
            assert pos in [Position.NURSE, Position.DOCTOR]


class TestGenerateBonusTotal:
    """测试奖金总额计算"""

    def test_bonus_total_calculation(self):
        """验证奖金计算"""
        bonus = generate_bonus_total(5000, 10.0)
        # 奖金应该在 5000 * 10 * 0.8 和 5000 * 10 * 1.2 之间
        assert 40000 <= bonus <= 60000

    def test_invalid_base_salary_raises_error(self):
        """验证无效基本工资"""
        with pytest.raises(ValueError):
            generate_bonus_total(0, 10.0)
        with pytest.raises(ValueError):
            generate_bonus_total(-1000, 10.0)

    def test_invalid_contribution_raises_error(self):
        """验证无效贡献系数"""
        with pytest.raises(ValueError):
            generate_bonus_total(5000, 0)
        with pytest.raises(ValueError):
            generate_bonus_total(5000, -1)


class TestGenerateDepartment:
    """测试完整科室生成"""

    def test_generate_department_returns_valid_department(self):
        """验证生成有效科室"""
        dept = generate_department("测试科", 5)
        assert dept.name == "测试科"
        assert dept.member_count == 5
        assert dept.bonus_total > 0

    def test_generate_sample_departments(self):
        """验证样本科室生成"""
        dept_5 = generate_sample_department_5()
        assert dept_5.member_count == 5

        dept_10 = generate_sample_department_10()
        assert dept_10.member_count == 10

        dept_15 = generate_sample_department_15()
        assert dept_15.member_count == 15


class TestSaveDepartmentToCsv:
    """测试CSV保存"""

    def test_save_creates_csv_file(self, tmp_path):
        """验证保存CSV文件"""
        dept = generate_department("测试科", 5)
        csv_path = tmp_path / "test_dept.csv"
        save_department_to_csv(dept, str(csv_path))

        assert csv_path.exists()

        # 验证内容
        content = csv_path.read_text(encoding="utf-8")
        assert "测试科" in content
        assert dept.members[0].name in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])