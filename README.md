# 科室二次分配公平感模拟器

让护士长输入科室成员贡献数据，用博弈论模型模拟不同分配方案的公平感指数，输出最优建议方案。

## 核心功能

- **博弈论均衡计算**：使用 Shapley 值 + 基尼系数评估分配公平性
- **纳什均衡引擎**：基于 nashpy 计算稳定分配方案
- **多种分配策略**：平均分配、年资系数、技术难度、夜班权重等
- **抱怨风险预测**：预测潜在抱怨成员，输出风险名单
- **HTML 可视化报告**：生成包含图表的分析报告

## 技术栈

- Python 3.10+
- nashpy（博弈论）
- rich（CLI 界面）
- Jinja2（模板引擎）
- matplotlib（可视化）
- scipy（数值计算）

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 准备数据

创建 CSV 文件，格式如下：

```csv
name,position,seniority,contribution_score
张三,护士,5,0.8
李四,护师,8,0.9
王五,护士长,12,1.0
```

### 运行分析

```bash
python main.py --data data/sample_department_10.csv --report
```

### 交互式向导

```bash
python main.py --interactive
```

## 项目结构

```
department-bonus-fairness-simulator/
├── src/
│   ├── data_models.py        # 数据模型
│   ├── data_generator.py     # 模拟数据生成
│   ├── fairness_engine.py    # 公平感引擎
│   ├── game_theory_engine.py # 博弈论引擎
│   ├── distribution_generator.py  # 分配方案生成
│   ├── satisfaction_predictor.py   # 抱怨风险预测
│   ├── analyzer.py          # 主分析流程
│   ├── cli.py               # 命令行工具
│   ├── report_generator.py  # HTML 报告生成
│   └── visualizer.py        # 可视化
├── templates/
│   └── report_template.html  # 报告模板
├── data/
│   └── sample_*.csv          # 示例数据
├── main.py                   # 主入口
└── requirements.txt          # 依赖
```

## 命令行参数

| 参数 | 说明 |
|------|------|
| `--data <file>` | 输入科室数据 CSV |
| `--report` | 生成 HTML 报告 |
| `--scheme <name>` | 指定分配方案 |
| `--interactive` | 交互式向导模式 |
| `--output <dir>` | 输出目录 |
| `--verbose` | 调试模式 |

## 示例数据

项目包含 3 组不同规模的示例数据，可直接用于演示和测试：

| 文件 | 科室 | 人数 | 特点 |
|------|------|------|------|
| `data/sample_department_5.csv` | 内科五区 | 5人 | 小组室，适合快速演示 |
| `data/sample_department_10.csv` | 外科十区 | 10人 | 中等规模，标准场景 |
| `data/sample_department_15.csv` | 急诊科 | 15人 | 大科室，多岗位综合 |

### 使用示例数据运行分析

```bash
# 5人科室分析
python main.py --data data/sample_department_5.csv --report

# 10人科室分析（推荐首次使用）
python main.py --data data/sample_department_10.csv --report

# 15人科室分析
python main.py --data sample_department_15.csv --report
```

### 示例数据结构

CSV 文件包含以下字段：

| 字段 | 说明 | 示例 |
|------|------|------|
| `department_name` | 科室名称 | 内科五区 |
| `bonus_total` | 奖金总额（元） | 24797.76 |
| `name` | 成员姓名 | 张三 |
| `position` | 岗位 | 护士/医生/技术员/行政/其他 |
| `seniority` | 年资（年） | 5 |
| `contribution_score` | 贡献系数 | 0.8 |
| `night_shift_ratio` | 夜班占比 | 0.3 |
| `technical_difficulty` | 技术难度系数 | 1.2 |

### 生成新的示例数据

如需生成新的随机示例数据，可直接运行：

```bash
cd department-bonus-fairness-simulator
python src/data_generator.py
```

这将在 `data/` 目录下重新生成 3 组示例数据文件。

## 输出示例

报告包含：

1. 公平感评分（基尼系数、Shapley 值）
2. 方案对比表格
3. 洛伦兹曲线图
4. 抱怨风险热力图
5. 最优方案推荐

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |