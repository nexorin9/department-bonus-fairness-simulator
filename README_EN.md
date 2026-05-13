# Department Bonus Fairness Simulator

A tool for department heads (e.g., head nurses) to input team member contribution data, simulate fairness perception indices across different distribution schemes using game theory models, and output optimal recommended allocation plans.

## Core Features

- **Game Theory Equilibrium Calculation**: Uses Shapley value + Gini coefficient to evaluate distribution fairness
- **Nash Equilibrium Engine**: Computes stable allocation schemes based on nashpy
- **Multiple Distribution Strategies**: Equal split, seniority coefficient, technical difficulty, night shift weight, etc.
- **Complaint Risk Prediction**: Predicts potential complaining members and outputs risk lists
- **HTML Visualization Report**: Generates analysis reports with charts

## Tech Stack

- Python 3.10+
- nashpy (Game Theory)
- rich (CLI Interface)
- Jinja2 (Template Engine)
- matplotlib (Visualization)
- scipy (Numerical Computation)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Prepare Data

Create a CSV file with the following format:

```csv
name,position,seniority,contribution_score
Zhang San,Nurse,5,0.8
Li Si,Senior Nurse,8,0.9
Wang Wu,Head Nurse,12,1.0
```

### Run Analysis

```bash
python main.py --data data/sample_department_10.csv --report
```

### Interactive Wizard

```bash
python main.py --interactive
```

## Project Structure

```
department-bonus-fairness-simulator/
├── src/
│   ├── data_models.py        # Data Models
│   ├── data_generator.py     # Simulation Data Generator
│   ├── fairness_engine.py    # Fairness Engine
│   ├── game_theory_engine.py # Game Theory Engine
│   ├── distribution_generator.py  # Distribution Scheme Generator
│   ├── satisfaction_predictor.py   # Complaint Risk Predictor
│   ├── analyzer.py          # Main Analysis Flow
│   ├── cli.py               # Command Line Tool
│   ├── report_generator.py  # HTML Report Generator
│   └── visualizer.py        # Visualization
├── templates/
│   └── report_template.html  # Report Template
├── data/
│   └── sample_*.csv          # Sample Data
├── main.py                   # Main Entry
└── requirements.txt          # Dependencies
```

## Command Line Arguments

| Argument | Description |
|----------|-------------|
| `--data <file>` | Input department data CSV |
| `--report` | Generate HTML report |
| `--scheme <name>` | Specify distribution scheme |
| `--interactive` | Interactive wizard mode |
| `--output <dir>` | Output directory |
| `--verbose` | Debug mode |

## Sample Data

The project includes 3 sets of sample data at different scales, suitable for demonstration and testing:

| File | Department | Headcount | Characteristics |
|------|------------|-----------|-----------------|
| `data/sample_department_5.csv` | Internal Medicine Ward 5 | 5 | Small team, quick demo |
| `data/sample_department_10.csv` | Surgery Ward 10 | 10 | Medium scale, standard scenario |
| `data/sample_department_15.csv` | Emergency Department | 15 | Large department, multi-role comprehensive |

### Run Analysis with Sample Data

```bash
# 5-person department analysis
python main.py --data data/sample_department_5.csv --report

# 10-person department analysis (recommended for first use)
python main.py --data data/sample_department_10.csv --report

# 15-person department analysis
python main.py --data sample_department_15.csv --report
```

### Sample Data Structure

The CSV file contains the following fields:

| Field | Description | Example |
|-------|-------------|---------|
| `department_name` | Department name | Internal Medicine Ward 5 |
| `bonus_total` | Total bonus (CNY) | 24797.76 |
| `name` | Member name | Zhang San |
| `position` | Position | Nurse/Doctor/Technician/Admin/Other |
| `seniority` | Seniority (years) | 5 |
| `contribution_score` | Contribution coefficient | 0.8 |
| `night_shift_ratio` | Night shift ratio | 0.3 |
| `technical_difficulty` | Technical difficulty coefficient | 1.2 |

### Generate New Sample Data

To generate new random sample data, run:

```bash
cd department-bonus-fairness-simulator
python src/data_generator.py
```

This will regenerate 3 sets of sample data files in the `data/` directory.

## Output Examples

The report includes:

1. Fairness scores (Gini coefficient, Shapley value)
2. Scheme comparison table
3. Lorenz curve chart
4. Complaint risk heatmap
5. Optimal scheme recommendation
