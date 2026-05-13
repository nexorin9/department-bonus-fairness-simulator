"""
科室二次分配公平感模拟器 - 主入口

支持 CLI 完整调用。
"""

import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.cli import cli


def main():
    """主入口函数"""
    cli()


if __name__ == "__main__":
    main()