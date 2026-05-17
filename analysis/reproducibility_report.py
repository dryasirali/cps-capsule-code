"""Generate a reproducibility report for the latest experiment outputs."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.capsule import METHOD_LABELS
from simulation.utils import ensure_dirs, load_yaml


def _sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "not available"


def _pkg_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "not installed"


def _pdf_pages(log_path: Path) -> str:
    if not log_path.exists():
        return "not available"
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    import re

    matches = re.findall(r"Output written on .*?\((\d+) pages?", text)
    return matches[-1] if matches else "not available"


def _pdf_pages_first_available(*log_paths: Path) -> str:
    for log_path in log_paths:
        pages = _pdf_pages(log_path)
        if pages != "not available":
            return pages
    return "not available"


def write_reproducibility_report() -> Path:
    cfg = load_yaml("config/default.yaml")
    grid = load_yaml("config/experiment_grid.yaml")
    scenarios = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    metrics_path = ROOT / "results" / "csv" / "metrics_by_run.csv"
    summary_path = ROOT / "results" / "csv" / "summary_by_method_scenario.csv"
    sensitivity_path = ROOT / "results" / "csv" / "sensitivity_summary.csv"
    runtime_path = ROOT / "results" / "csv" / "runtime_by_step.csv"
    validation3d_metrics_path = ROOT / "results" / "csv" / "validation3d_metrics.csv"
    quadrotor_metrics_path = ROOT / "results" / "csv" / "quadrotor_validation_metrics.csv"
    rehandover_stress_path = ROOT / "results" / "csv" / "rehandover_stress_summary.csv"
    evasive_path = ROOT / "results" / "csv" / "evasive_acceptance_summary.csv"
    trust_calibration_path = ROOT / "results" / "csv" / "trust_calibration_summary.csv"
    out = ROOT / "results" / "reproducibility_report.md"
    ensure_dirs([out.parent])

    runs = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    validation3d_runs = pd.read_csv(validation3d_metrics_path) if validation3d_metrics_path.exists() else pd.DataFrame()
    quadrotor_runs = pd.read_csv(quadrotor_metrics_path) if quadrotor_metrics_path.exists() else pd.DataFrame()
    rehandover_stress = pd.read_csv(rehandover_stress_path) if rehandover_stress_path.exists() else pd.DataFrame()
    evasive = pd.read_csv(evasive_path) if evasive_path.exists() else pd.DataFrame()
    runtime = pd.read_csv(runtime_path, usecols=["scenario", "method", "seed"]) if runtime_path.exists() else pd.DataFrame()
    calibration = pd.read_csv(trust_calibration_path) if trust_calibration_path.exists() else pd.DataFrame()
    lines = [
        "# Reproducibility Report",
        "",
        f"- Generated at (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Git commit/hash: {_git_hash()}",
        f"- Python executable: {sys.executable}",
        f"- Python version: {platform.python_version()}",
        f"- Platform: {platform.platform()}",
        "",
        "## Package Versions",
        "",
    ]
    for pkg in ["numpy", "pandas", "matplotlib", "yaml", "pytest", "cvxpy"]:
        lines.append(f"- {pkg}: {_pkg_version(pkg)}")
    lines.extend(
        [
            "",
            "## Experiment Grid",
            "",
            f"- Seeds: {cfg['simulation']['monte_carlo_seeds']}",
            f"- Number of seeds: {len(cfg['simulation']['monte_carlo_seeds'])}",
            f"- Scenarios: {', '.join(grid['default_scenarios'])}",
            f"- Methods: {', '.join(grid['methods'])}",
            f"- Number of completed runs in metrics CSV: {len(runs)}",
            f"- Number of raw runtime step records: {len(runtime)}",
            f"- 3D validation runs: {len(validation3d_runs)}",
            f"- Nonlinear-attitude quadrotor validation runs: {len(quadrotor_runs)}",
            f"- Re-handover stress cases: {len(rehandover_stress)}",
            f"- Targeted CCTS-evasive containment rows: {len(evasive)}",
            f"- CCTS calibration operating points: {len(calibration)}",
            "- Final main PDF path: paper/main_revised_latest.pdf",
            f"- Final main PDF page count: {_pdf_pages_first_available(ROOT / 'paper' / 'main_revised_latest.log', ROOT / 'paper' / 'main_revised.log', ROOT / 'paper' / 'main.log')}",
            "- Complete integrated PDF path: paper/main_complete.pdf",
            f"- Complete integrated PDF page count: {_pdf_pages(ROOT / 'paper' / 'main_complete.log')}",
            "- Final supplementary PDF path: supplementary/supplementary.pdf",
            f"- Final supplementary PDF page count: {_pdf_pages(ROOT / 'supplementary' / 'supplementary.log')}",
            "",
            "## Scenario Labels",
            "",
        ]
    )
    for name, scfg in scenarios.items():
        lines.append(f"- {name}: {scfg.get('label', name)}")
    lines.extend(["", "## Method Labels", ""])
    for method in grid["methods"]:
        lines.append(f"- {method}: {METHOD_LABELS.get(method, method)}")
    lines.extend(
        [
            "",
            "## Output Files and SHA-256 Checksums",
            "",
        ]
    )
    outputs = [
        metrics_path,
        summary_path,
        ROOT / "results" / "csv" / "timeseries_samples.csv",
        runtime_path,
        sensitivity_path,
        ROOT / "results" / "tables" / "primary_metrics.tex",
        ROOT / "results" / "tables" / "per_scenario_metrics.tex",
        ROOT / "results" / "figures" / "cps_capsule_architecture.pdf",
        ROOT / "results" / "figures" / "trajectory_major_scenarios.pdf",
        ROOT / "results" / "figures" / "mission_safety_pareto.pdf",
        ROOT / "results" / "figures" / "trust_shield_mixed.pdf",
        ROOT / "results" / "figures" / "rehandover_detail_S2_dos.pdf",
        ROOT / "results" / "csv" / "trust_calibration_samples.csv",
        ROOT / "results" / "csv" / "trust_calibration_roc.csv",
        ROOT / "results" / "csv" / "trust_calibration_summary.csv",
        ROOT / "results" / "csv" / "validation3d_timeseries.csv",
        ROOT / "results" / "csv" / "validation3d_metrics.csv",
        ROOT / "results" / "csv" / "validation3d_summary.csv",
        ROOT / "results" / "csv" / "quadrotor_validation_timeseries.csv",
        ROOT / "results" / "csv" / "quadrotor_validation_metrics.csv",
        ROOT / "results" / "csv" / "quadrotor_validation_summary.csv",
        ROOT / "results" / "csv" / "rehandover_stress_runs.csv",
        ROOT / "results" / "csv" / "rehandover_stress_summary.csv",
        ROOT / "results" / "csv" / "evasive_acceptance_runs.csv",
        ROOT / "results" / "csv" / "evasive_acceptance_summary.csv",
        ROOT / "results" / "tables" / "outcome_taxonomy.tex",
        ROOT / "results" / "tables" / "unsafe_command_acceptance.tex",
        ROOT / "results" / "tables" / "rehandover_stress.tex",
        ROOT / "results" / "tables" / "trust_calibration.tex",
        ROOT / "results" / "tables" / "validation3d_metrics.tex",
        ROOT / "results" / "tables" / "quadrotor_validation_metrics.tex",
        ROOT / "results" / "figures" / "trust_calibration_roc.pdf",
        ROOT / "results" / "figures" / "validation3d_trajectories.pdf",
        ROOT / "results" / "figures" / "validation3d_attack_response.pdf",
        ROOT / "results" / "figures" / "quadrotor_validation_trajectories.pdf",
        ROOT / "results" / "figures" / "quadrotor_evasive_response.pdf",
        ROOT / "paper" / "main.pdf",
        ROOT / "paper" / "main_revised.pdf",
        ROOT / "paper" / "main_revised_latest.pdf",
        ROOT / "paper" / "main_complete.tex",
        ROOT / "paper" / "main_complete.pdf",
        ROOT / "supplementary" / "supplementary.tex",
        ROOT / "supplementary" / "supplementary.pdf",
    ]
    for path in outputs:
        rel = path.relative_to(ROOT)
        lines.append(f"- `{rel}`: `{_sha256(path)}`")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(write_reproducibility_report())
