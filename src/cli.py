"""
CLI 命令行工具

使用 rich 库实现交互式 CLI 工具，支持数据导入、方案比较、报告生成。
"""

import click
import sys
import json
import os
from typing import Optional, List, Dict, Any
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from .data_models import load_department_from_csv, load_department_from_json, Department, Position, Employee
from .distribution_generator import generate_all_schemes, compare_schemes, rank_schemes, weighted_distribution
from .fairness_engine import shapley_value, build_coalition_values, gini_coefficient, equality_score, equity_score
from .analyzer import analyze_department, generate_recommendations, AnalysisResult
from .game_theory_engine import build_payoff_matrix, nash_equilibrium, find_stable_distribution
from .satisfaction_predictor import complaint_risk_score, high_risk_members
from .report_generator import generate_report as gen_html_report
from .visualizer import generate_all_charts
from .sensitivity_analyzer import (
    sensitivity_analysis,
    sensitivity_analysis_for_all,
    plot_sensitivity_curves,
    get_sensitivity_summary
)


console = Console()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """科室二次分配公平感模拟器

    帮助护士长分析不同分配方案的公平感指数，输出最优建议方案。
    """
    pass


@cli.command("load-data")
@click.option("--csv", "csv_path", type=click.Path(exists=True), help="CSV 文件路径")
@click.option("--json", "json_path", type=click.Path(exists=True), help="JSON 文件路径")
@click.option("--verbose", is_flag=True, help="显示详细信息")
def load_data(csv_path: Optional[str], json_path: Optional[str], verbose: bool):
    """导入科室数据"""
    if not csv_path and not json_path:
        console.print("[red]错误: 请指定 --csv 或 --json 参数[/red]")
        sys.exit(1)

    try:
        if csv_path:
            department = load_department_from_csv(csv_path)
        else:
            department = load_department_from_json(json_path)

        console.print(f"[green]成功加载科室数据: {department.name}[/green]")
        console.print(f"成员数量: {department.member_count}")
        console.print(f"奖金总额: {department.bonus_total} 元")

        if verbose:
            console.print("\n[bold]成员列表:[/bold]")
            table = Table(box=box.ROUNDED)
            table.add_column("姓名", style="cyan")
            table.add_column("岗位", style="magenta")
            table.add_column("年资", style="green")
            table.add_column("贡献系数", style="yellow")
            table.add_column("夜班占比", style="blue")

            for member in department.members:
                table.add_row(
                    member.name,
                    member.position.value,
                    str(member.seniority),
                    f"{member.contribution_score:.2f}",
                    f"{member.night_shift_ratio:.1%}"
                )
            console.print(table)

    except Exception as e:
        console.print(f"[red]加载数据失败: {e}[/red]")
        sys.exit(1)


@cli.command("list-schemes")
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="科室数据文件路径")
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table", help="输出格式")
def list_schemes(data_path: str, output_format: str):
    """列出所有可用的分配方案"""
    try:
        # 加载数据
        if data_path.endswith(".json"):
            department = load_department_from_json(data_path)
        else:
            department = load_department_from_csv(data_path)

        # 生成所有方案
        schemes = generate_all_schemes(department.bonus_total, department.members)

        if output_format == "json":
            result = {}
            for name, distribution in schemes.items():
                result[name] = {
                    member: f"{amount:.2f}" for member, amount in distribution.items()
                }
            console.print_json(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            console.print(f"[bold]可用分配方案（共 {len(schemes)} 种）:[/bold]\n")

            table = Table(box=box.ROUNDED, show_header=True)
            table.add_column("序号", style="dim", width=4)
            table.add_column("方案名称", style="cyan bold")
            table.add_column("说明", style="white")

            scheme_descriptions = {
                "平均分配": "每人相同金额，最平等但可能忽视个体差异",
                "年资系数": "按工作年限比例分配，照顾老员工",
                "贡献系数": "按贡献评分分配，奖励高效员工",
                "综合分配": "年资+贡献+夜班+技术难度各25%",
                "护理岗偏好": "年资和夜班权重较高，适合护理团队",
                "医生岗偏好": "贡献和技术难度权重较高，适合医疗团队",
            }

            for i, name in enumerate(schemes.keys(), 1):
                desc = scheme_descriptions.get(name, "")
                table.add_row(str(i), name, desc)

            console.print(table)

            console.print("\n[dim]使用 --format json 查看详细分配金额[/dim]")

    except Exception as e:
        console.print(f"[red]列出方案失败: {e}[/red]")
        sys.exit(1)


@cli.command("run-analysis")
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="科室数据文件路径")
@click.option("--scheme", "scheme_name", multiple=True, help="指定分析的方案（可多次指定）")
@click.option("--weights", "weights_str", help="自定义权重，格式：seniority=0.3,contribution=0.3,night_shift=0.2,technical=0.2")
@click.option("--output", "output_path", type=click.Path(), help="输出结果到文件")
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table", help="输出格式")
@click.option("--report", "report_path", type=click.Path(), help="生成 HTML 报告到指定路径")
@click.option("--charts", "charts_dir", type=click.Path(), help="生成可视化图表到指定目录")
def run_analysis(data_path: str, scheme_name: tuple, weights_str: Optional[str], output_path: Optional[str], output_format: str, report_path: Optional[str], charts_dir: Optional[str]):
    """运行分析"""
    try:
        # 加载数据
        if data_path.endswith(".json"):
            department = load_department_from_json(data_path)
        else:
            department = load_department_from_csv(data_path)

        # 生成或筛选方案
        all_schemes = generate_all_schemes(department.bonus_total, department.members)

        # 解析自定义权重
        if weights_str:
            try:
                weight_dict = {}
                for pair in weights_str.split(","):
                    key, value = pair.split("=")
                    weight_dict[key.strip()] = float(value.strip())
                # 添加自定义权重方案
                custom_scheme_name = "自定义权重"
                all_schemes[custom_scheme_name] = weighted_distribution(
                    department.bonus_total, department.members, weight_dict
                )
                console.print(f"[green]已添加自定义权重方案: {weight_dict}[/green]")
            except Exception as e:
                console.print(f"[red]权重解析失败: {e}[/red]")
                sys.exit(1)

        if scheme_name:
            schemes = {name: all_schemes[name] for name in scheme_name if name in all_schemes}
            if not schemes:
                console.print("[red]错误: 未找到指定的方案[/red]")
                console.print(f"[yellow]可用方案: {', '.join(all_schemes.keys())}[/yellow]")
                sys.exit(1)
        else:
            schemes = all_schemes

        # 运行分析
        result = analyze_department(department, schemes)

        # 输出结果
        if output_format == "json":
            output_data = {
                "department": department.name,
                "bonus_total": department.bonus_total,
                "member_count": department.member_count,
                "best_scheme": result.best_scheme,
                "high_risk_count": result.high_risk_count,
                "schemes": {},
            }

            for name, metrics in result.scheme_metrics.items():
                output_data["schemes"][name] = {
                    "gini": round(metrics["gini"], 4),
                    "equality": round(metrics["equality"], 2),
                    "equity": round(metrics["equity"], 2),
                    "fairness_score": round(metrics["fairness_score"], 2),
                }

            json_output = json.dumps(output_data, ensure_ascii=False, indent=2)
            if output_path:
                Path(output_path).write_text(json_output, encoding="utf-8")
                console.print(f"[green]结果已保存到: {output_path}[/green]")
            else:
                console.print_json(json_output)
        else:
            # 表格输出
            console.print(Panel.fit(
                f"[bold cyan]{department.name}[/bold cyan] - 分析报告\n"
                f"奖金总额: {department.bonus_total} 元 | 成员: {department.member_count} 人",
                border_style="green"
            ))

            # 方案对比表
            console.print("\n[bold]方案指标对比:[/bold]")
            table = Table(box=box.ROUNDED, show_header=True)
            table.add_column("方案", style="cyan", width=12)
            table.add_column("基尼系数", justify="right", width=10)
            table.add_column("平等度", justify="right", width=10)
            table.add_column("公平度", justify="right", width=10)
            table.add_column("最小/最大", justify="right", width=14)

            for name, metrics in result.scheme_metrics.items():
                min_val = metrics.get("min", 0)
                max_val = metrics.get("max", 0)
                min_max = f"{min_val:.0f}/{max_val:.0f}"

                # 标记最佳方案
                style = "[green]" if name == result.best_scheme else ""
                table.add_row(
                    f"{style}{name}",
                    f"{style}{metrics['gini']:.4f}",
                    f"{style}{metrics['equality']:.1f}",
                    f"{style}{metrics['equity']:.1f}",
                    f"{style}{min_max}",
                )

            console.print(table)

            # 推荐方案
            console.print(f"\n[bold green]推荐方案: {result.best_scheme}[/bold green]")
            console.print(f"高风险成员数: {result.high_risk_count}")

            if output_path:
                output_data = {
                    "department": department.name,
                    "best_scheme": result.best_scheme,
                    "high_risk_count": result.high_risk_count,
                }
                Path(output_path).write_text(json.dumps(output_data, ensure_ascii=False), encoding="utf-8")
                console.print(f"[green]摘要已保存到: {output_path}[/green]")

            # 生成 HTML 报告
            if report_path:
                try:
                    os.makedirs(os.path.dirname(report_path) if os.path.dirname(report_path) else ".", exist_ok=True)
                    gen_html_report(result, report_path)
                    console.print(f"[green]HTML 报告已生成: {report_path}[/green]")
                except Exception as e:
                    console.print(f"[yellow]报告生成失败: {e}[/yellow]")

            # 生成可视化图表
            if charts_dir:
                try:
                    os.makedirs(charts_dir, exist_ok=True)
                    chart_paths = generate_all_charts(result, charts_dir)
                    console.print(f"[green]可视化图表已生成到: {charts_dir}[/green]")
                    for chart_name, chart_path in chart_paths.items():
                        console.print(f"  - {chart_name}: {chart_path}")
                except Exception as e:
                    console.print(f"[yellow]图表生成失败: {e}[/yellow]")

    except Exception as e:
        console.print(f"[red]分析失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command("compare")
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="科室数据文件路径")
@click.option("--schemes", "scheme_names", required=True, help="要对比的方案（逗号分隔）")
@click.option("--output", "output_path", type=click.Path(), help="输出结果到文件")
def compare(data_path: str, scheme_names: str, output_path: Optional[str]):
    """对比指定方案"""
    try:
        # 加载数据
        if data_path.endswith(".json"):
            department = load_department_from_json(data_path)
        else:
            department = load_department_from_csv(data_path)

        # 解析方案名
        names = [s.strip() for s in scheme_names.split(",")]
        all_schemes = generate_all_schemes(department.bonus_total, department.members)

        schemes = {}
        missing = []
        for name in names:
            if name in all_schemes:
                schemes[name] = all_schemes[name]
            else:
                missing.append(name)

        if missing:
            console.print(f"[yellow]警告: 未找到方案 {', '.join(missing)}[/yellow]")

        if not schemes:
            console.print("[red]错误: 没有有效的方案可对比[/red]")
            sys.exit(1)

        # 对比方案
        comparison = compare_schemes(schemes)

        # 输出
        console.print(Panel.fit(
            f"[bold cyan]{department.name}[/bold cyan] - 方案对比\n"
            f"对比方案: {', '.join(schemes.keys())}",
            border_style="blue"
        ))

        table = Table(box=box.ROUNDED, show_header=True)
        table.add_column("方案", style="cyan", width=12)
        table.add_column("基尼系数", justify="right", width=10)
        table.add_column("平等度", justify="right", width=10)
        table.add_column("公平度", justify="right", width=10)
        table.add_column("均值", justify="right", width=10)
        table.add_column("标准差", justify="right", width=10)

        for name, metrics in comparison.items():
            table.add_row(
                name,
                f"{metrics['gini']:.4f}",
                f"{metrics['equality']:.1f}",
                f"{metrics['equity']:.1f}",
                f"{metrics['mean']:.2f}",
                f"{metrics['std']:.2f}",
            )

        console.print(table)

        # 详细分配
        console.print("\n[bold]各方案分配明细:[/bold]")
        for name, distribution in schemes.items():
            console.print(f"\n[cyan]{name}:[/cyan]")
            dist_table = Table(box=box.MINIMAL, show_header=False)
            dist_table.add_column("成员", width=10)
            dist_table.add_column("金额", justify="right", width=10)

            for member_name, amount in distribution.items():
                dist_table.add_row(member_name, f"{amount:.2f} 元")

            console.print(dist_table)

        # 排名
        ranked = rank_schemes(comparison, "equality")
        console.print("\n[bold]按平等度排名:[/bold]")
        for i, (name, score) in enumerate(ranked, 1):
            console.print(f"  {i}. [green]{name}[/green]: {score:.2f}")

        if output_path:
            output_data = {
                "department": department.name,
                "comparison": {name: dict(metrics) for name, metrics in comparison.items()},
                "ranking": [(name, score) for name, score in ranked],
            }
            Path(output_path).write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"\n[green]对比结果已保存到: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]对比失败: {e}[/red]")
        sys.exit(1)


@cli.command("recommend")
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="科室数据文件路径")
@click.option("--output", "output_path", type=click.Path(), help="输出结果到文件")
@click.option("--detail", is_flag=True, help="显示详细建议")
def recommend(data_path: str, output_path: Optional[str], detail: bool):
    """获取最优分配方案建议"""
    try:
        # 加载数据
        if data_path.endswith(".json"):
            department = load_department_from_json(data_path)
        else:
            department = load_department_from_csv(data_path)

        # 运行完整分析
        result = analyze_department(department)
        recommendations = generate_recommendations(result)

        # 输出
        console.print(Panel.fit(
            f"[bold green]最优方案推荐[/bold green] - {department.name}",
            border_style="green"
        ))

        console.print(f"\n[bold cyan]推荐方案: {recommendations['recommended_scheme']}[/bold cyan]")

        if recommendations["reason"]:
            console.print("\n[bold]推荐理由:[/bold]")
            for reason in recommendations["reason"]:
                console.print(f"  • {reason}")

        if recommendations["warnings"]:
            console.print("\n[bold]注意事项:[/bold]")
            for warning in recommendations["warnings"]:
                console.print(f"  ⚠ {warning}")

        if recommendations["metrics"]:
            console.print("\n[bold]关键指标:[/bold]")
            metrics_table = Table(box=box.ROUNDED, show_header=False)
            metrics_table.add_column("指标", style="white", width=10)
            metrics_table.add_column("数值", style="cyan", justify="right")

            for metric, value in recommendations["metrics"].items():
                if isinstance(value, float):
                    metrics_table.add_row(metric, f"{value:.2f}")
                else:
                    metrics_table.add_row(metric, str(value))

            console.print(metrics_table)

        # 高风险成员
        if result.high_risk_count > 0:
            console.print(f"\n[bold][red]高风险成员（需关注）: {result.high_risk_count} 人[/red][/bold]")
            risk_table = Table(box=box.ROUNDED, show_header=True)
            risk_table.add_column("姓名", style="cyan")
            risk_table.add_column("风险评分", justify="right", width=10)
            risk_table.add_column("期望", justify="right", width=10)
            risk_table.add_column("实际", justify="right", width=10)
            risk_table.add_column("风险等级", width=10)

            for assessment in result.risk_assessments:
                if assessment["risk_level"] == "high":
                    risk_table.add_row(
                        assessment["member_name"],
                        f"[red]{assessment['risk_score']:.1f}[/red]",
                        f"{assessment['expected']:.2f}",
                        f"{assessment['actual']:.2f}",
                        "[red]高[/red]"
                    )

            console.print(risk_table)

        if detail:
            console.print("\n[bold]下一步建议:[/bold]")
            for i, step in enumerate(recommendations["next_steps"], 1):
                console.print(f"  {i}. {step}")

        if output_path:
            Path(output_path).write_text(json.dumps(recommendations, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"\n[green]建议已保存到: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]获取推荐失败: {type(e).__name__}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command("interactive")
@click.option("--data", "data_path", type=click.Path(exists=True), help="预加载数据文件路径")
def interactive(data_path: Optional[str]):
    """启动交互式向导模式"""
    from .data_generator import generate_department_members, generate_bonus_total

    console.print(Panel.fit(
        "[bold cyan]科室二次分配公平感模拟器[/bold cyan] - 交互式向导",
        border_style="green"
    ))

    # 步骤1：选择数据来源
    console.print("\n[bold]步骤 1/4: 选择数据来源[/bold]")

    use_simulated = False
    department = None

    if data_path:
        try:
            if data_path.endswith(".json"):
                department = load_department_from_json(data_path)
            else:
                department = load_department_from_csv(data_path)
            console.print(f"[green]已加载数据: {department.name}[/green]")
        except Exception as e:
            console.print(f"[red]加载失败: {e}[/red]")

    if department is None:
        choice = click.prompt(
            "\n请选择（1=使用模拟数据，2=输入数据路径）",
            type=int,
            default=1
        )

        if choice == 1:
            use_simulated = True
            n_members = click.prompt("请输入模拟成员数量", type=int, default=10)
            members = generate_department_members(n_members)
            bonus_total = generate_bonus_total()
            department = Department(
                name="模拟科室",
                bonus_total=bonus_total,
                members=members
            )
            console.print(f"[green]已生成模拟数据: {n_members} 名成员，奖金总额 {bonus_total} 元[/green]")
        else:
            path = click.prompt("请输入数据文件路径")
            if path.endswith(".json"):
                department = load_department_from_json(path)
            else:
                department = load_department_from_csv(path)

    # 步骤2：设置奖金总额
    console.print("\n[bold]步骤 2/4: 奖金总额[/bold]")
    console.print(f"当前奖金总额: {department.bonus_total} 元")
    change = click.prompt("是否修改？(y/n)", default="n")
    if change.lower() == "y":
        new_total = click.prompt("请输入新的奖金总额", type=float)
        department = Department(
            name=department.name,
            bonus_total=new_total,
            members=department.members
        )

    # 步骤3：选择分配方案
    console.print("\n[bold]步骤 3/4: 选择分配方案[/bold]")
    schemes = generate_all_schemes(department.bonus_total, department.members)

    console.print("可用方案:")
    for i, name in enumerate(schemes.keys(), 1):
        console.print(f"  {i}. {name}")

    console.print("\n使用所有方案进行分析（按回车）")
    click.prompt("", default="")

    # 步骤4：运行分析
    console.print("\n[bold]步骤 4/4: 分析结果[/bold]")
    result = analyze_department(department)

    console.print(f"\n[bold green]推荐方案: {result.best_scheme}[/bold green]")
    console.print(f"高风险成员数: {result.high_risk_count}")

    console.print("\n[bold]各方案排名（按平等度）:[/bold]")
    for i, (name, score) in enumerate(result.ranked_schemes, 1):
        console.print(f"  {i}. {name}: {score:.2f}")

    # 保存选项
    save = click.prompt("\n是否保存分析结果？(y/n)", default="n")
    if save.lower() == "y":
        output_file = click.prompt("请输入输出文件路径", default="analysis_result.json")
        output_data = {
            "department": department.name,
            "bonus_total": department.bonus_total,
            "best_scheme": result.best_scheme,
            "high_risk_count": result.high_risk_count,
        }
        Path(output_file).write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]结果已保存到: {output_file}[/green]")

    console.print("\n[bold cyan]感谢使用！[/bold cyan]")


@cli.command("compare-departments")
@click.option("--departments", "dept_paths", multiple=True, required=True, help="多个科室数据文件路径（至少2个）")
@click.option("--scheme", "scheme_name", multiple=True, help="指定分析的方案（可多次指定）")
@click.option("--weights", "weights_str", help="自定义权重，格式：seniority=0.3,contribution=0.3,night_shift=0.2,technical=0.2")
@click.option("--output", "output_path", type=click.Path(), help="输出结果到文件")
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table", help="输出格式")
def compare_departments(dept_paths: tuple, scheme_name: tuple, weights_str: Optional[str], output_path: Optional[str], output_format: str):
    """横向对比多个科室的分配公平感"""
    if len(dept_paths) < 2:
        console.print("[red]错误: 至少需要2个科室数据文件[/red]")
        sys.exit(1)

    from .analyzer import cross_department_comparison, analyze_multiple_departments
    from .data_models import load_department_from_csv, load_department_from_json

    try:
        # 加载所有科室数据
        departments = []
        for path in dept_paths:
            if path.endswith(".json"):
                dept = load_department_from_json(path)
            else:
                dept = load_department_from_csv(path)
            departments.append(dept)

        console.print(Panel.fit(
            f"[bold cyan]多科室横向对比[/bold cyan]\n"
            f"参与科室数: {len(departments)}",
            border_style="blue"
        ))

        # 运行横向对比
        scheme_list = list(scheme_name) if scheme_name else None

        # 解析自定义权重
        if weights_str:
            try:
                weight_dict = {}
                for pair in weights_str.split(","):
                    key, value = pair.split("=")
                    weight_dict[key.strip()] = float(value.strip())
                console.print(f"[green]已添加自定义权重方案: {weight_dict}[/green]")
            except Exception as e:
                console.print(f"[red]权重解析失败: {e}[/red]")
                sys.exit(1)
        else:
            weight_dict = None

        comparison = cross_department_comparison(departments, scheme_list, weight_dict)

        # 显示各科室概览
        console.print("\n[bold]参与科室:[/bold]")
        dept_table = Table(box=box.ROUNDED, show_header=True)
        dept_table.add_column("科室名称", style="cyan")
        dept_table.add_column("成员数", justify="right")
        dept_table.add_column("奖金总额", justify="right")
        dept_table.add_column("推荐方案", style="green")

        for dept_info in comparison["departments"]:
            best = comparison["best_schemes"].get(dept_info["name"], "N/A")
            dept_table.add_row(
                dept_info["name"],
                str(dept_info["member_count"]),
                f"{dept_info['bonus_total']:.0f} 元",
                best
            )
        console.print(dept_table)

        # 显示方案对比
        console.print(f"\n[bold]各方案平均指标:[/bold]")
        metric_table = Table(box=box.ROUNDED, show_header=True)
        metric_table.add_column("方案", style="cyan")
        metric_table.add_column("平均基尼系数", justify="right")
        metric_table.add_column("平均平等度", justify="right")
        metric_table.add_column("平均公平度", justify="right")

        for scheme_name in comparison["scheme_names"]:
            avg_gini = comparison["average_gini"].get(scheme_name, 0.0)
            avg_equality = comparison["average_equality"].get(scheme_name, 0.0)
            avg_equity = comparison["average_equity"].get(scheme_name, 0.0)

            metric_table.add_row(
                scheme_name,
                f"{avg_gini:.4f}",
                f"{avg_equality:.1f}",
                f"{avg_equity:.1f}"
            )
        console.print(metric_table)

        # 显示各指标最优方案
        console.print("\n[bold green]各指标最优方案:[/bold green]")
        overall_best = comparison["overall_best"]
        console.print(f"  基尼系数最低: {overall_best['gini']['scheme']} ({overall_best['gini']['value']:.4f})")
        console.print(f"  平等度最高: {overall_best['equality']['scheme']} ({overall_best['equality']['value']:.1f})")
        console.print(f"  公平度最高: {overall_best['equity']['scheme']} ({overall_best['equity']['value']:.1f})")

        # 保存结果
        if output_path:
            # 转换数据为可序列化格式
            output_data = {
                "departments": comparison["departments"],
                "scheme_names": comparison["scheme_names"],
                "best_schemes": comparison["best_schemes"],
                "average_gini": comparison["average_gini"],
                "average_equality": comparison["average_equality"],
                "average_equity": comparison["average_equity"],
                "overall_best": comparison["overall_best"],
            }
            Path(output_path).write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"\n[green]对比结果已保存到: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]多科室对比失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command("sensitivity")
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="科室数据文件路径")
@click.option("--member", "member_name", help="指定成员姓名（不指定则分析所有成员）")
@click.option("--range", "value_range", help="贡献系数变化范围，逗号分隔（如 0.5,0.75,1.0,1.25,1.5）")
@click.option("--output", "output_path", type=click.Path(), help="输出结果到文件")
@click.option("--charts", "charts_dir", type=click.Path(), help="生成敏感性分析图表到指定目录")
def sensitivity(data_path: str, member_name: Optional[str], value_range: Optional[str], output_path: Optional[str], charts_dir: Optional[str]):
    """敏感性分析：分析成员贡献系数变化对公平感的影响"""
    from .data_models import load_department_from_csv, load_department_from_json

    try:
        # 加载数据
        if data_path.endswith(".json"):
            department = load_department_from_json(data_path)
        else:
            department = load_department_from_csv(data_path)

        console.print(Panel.fit(
            f"[bold cyan]敏感性分析[/bold cyan] - {department.name}",
            border_style="blue"
        ))
        console.print(f"成员数量: {department.member_count}")

        # 解析值范围
        if value_range:
            try:
                range_list = [float(x.strip()) for x in value_range.split(",")]
            except Exception:
                console.print("[red]错误: 值范围格式不正确[/red]")
                sys.exit(1)
        else:
            range_list = None  # 使用默认值

        # 分析
        if member_name:
            # 分析指定成员
            target_member = None
            for m in department.members:
                if m.name == member_name:
                    target_member = m
                    break

            if not target_member:
                console.print(f"[red]错误: 未找到成员 {member_name}[/red]")
                console.print(f"[yellow]可用成员: {[m.name for m in department.members]}[/yellow]")
                sys.exit(1)

            result = sensitivity_analysis(target_member, range_list, department)

            console.print(f"\n[bold]成员: {result.member_name}[/bold]")
            console.print(f"原始贡献系数: {result.original_value}")
            console.print(f"影响分数: {result.impact_score:.2f}")

            console.print("\n[bold]公平感评分变化:[/bold]")
            table = Table(box=box.ROUNDED, show_header=True)
            table.add_column("贡献系数", justify="right")
            table.add_column("公平感评分", justify="right")
            table.add_column("基尼系数", justify="right")
            table.add_column("平等度", justify="right")

            for v, fairness, gini, equality in zip(
                result.value_range, result.fairness_scores,
                result.gini_values, result.equality_values
            ):
                table.add_row(f"{v:.2f}", f"{fairness:.2f}", f"{gini:.4f}", f"{equality:.1f}")

            console.print(table)

        else:
            # 分析所有成员
            results = sensitivity_analysis_for_all(department, range_list)

            console.print(f"\n[bold]敏感性排名（按影响分数）:[/bold]")
            summary = get_sensitivity_summary(results, top_n=5)

            table = Table(box=box.ROUNDED, show_header=True)
            table.add_column("排名", style="dim", width=4)
            table.add_column("成员", style="cyan")
            table.add_column("原始贡献系数", justify="right")
            table.add_column("影响分数", justify="right")
            table.add_column("敏感度", width=10)

            for i, result in enumerate(results, 1):
                if result.impact_score > 50:
                    sensitivity_level = "[red]高[/red]"
                elif result.impact_score > 25:
                    sensitivity_level = "[yellow]中[/yellow]"
                else:
                    sensitivity_level = "[green]低[/green]"

                table.add_row(
                    str(i),
                    result.member_name,
                    f"{result.original_value:.2f}",
                    f"{result.impact_score:.2f}",
                    sensitivity_level
                )

            console.print(table)

            console.print(f"\n[bold]摘要:[/bold]")
            console.print(f"  高敏感度成员: {summary['high_sensitivity_count']} 人")
            console.print(f"  中敏感度成员: {summary['medium_sensitivity_count']} 人")
            console.print(f"  低敏感度成员: {summary['low_sensitivity_count']} 人")

            if summary["top_sensitive_members"]:
                console.print("\n[bold yellow]最敏感的 3 位成员:[/bold yellow]")
                for m in summary["top_sensitive_members"]:
                    console.print(f"  • {m['name']}: 影响分数 {m['impact_score']:.2f}")

            # 保存结果
            if output_path:
                output_data = {
                    "department": department.name,
                    "member_count": department.member_count,
                    "results": [
                        {
                            "member_name": r.member_name,
                            "original_value": r.original_value,
                            "value_range": r.value_range,
                            "fairness_scores": r.fairness_scores,
                            "gini_values": r.gini_values,
                            "equality_values": r.equality_values,
                            "equity_values": r.equity_values,
                            "impact_score": r.impact_score,
                        }
                        for r in results
                    ],
                    "summary": summary,
                }
                Path(output_path).write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
                console.print(f"\n[green]结果已保存到: {output_path}[/green]")

        # 生成图表
        if charts_dir:
            try:
                os.makedirs(charts_dir, exist_ok=True)

                if member_name:
                    results = [sensitivity_analysis(
                        next(m for m in department.members if m.name == member_name),
                        range_list, department
                    )]
                else:
                    results = sensitivity_analysis_for_all(department, range_list)

                chart_paths = plot_sensitivity_curves(results, charts_dir)

                console.print(f"\n[green]敏感性分析图表已生成到: {charts_dir}[/green]")
                for name, path in chart_paths.items():
                    console.print(f"  - {name}: {path}")

            except Exception as e:
                console.print(f"[yellow]图表生成失败: {e}[/yellow]")

    except Exception as e:
        console.print(f"[red]敏感性分析失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


# 设置默认命令
if __name__ == "__main__":
    cli()