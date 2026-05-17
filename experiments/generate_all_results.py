"""Generate all experiment CSVs, figures, tables, and paper result snippets."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.make_tables import make_all_tables
from analysis.plot_results import make_all_plots
from analysis.reproducibility_report import write_reproducibility_report
from analysis.statistical_summary import write_statistical_summary
from experiments.run_3d_validation import run_validation3d
from experiments.run_batch_experiments import run_batch
from experiments.run_evasive_acceptance import run_evasive_acceptance
from experiments.run_false_command_trajectory_analysis import run_false_command_trajectory_analysis
from experiments.run_quadrotor_validation import run_quadrotor_validation
from experiments.run_rehandover_liveness import run_rehandover_liveness
from experiments.run_rehandover_stress import run_rehandover_stress
from experiments.run_sensitivity_analysis import run_sensitivity
from experiments.run_trust_calibration import run_trust_calibration


def main() -> None:
    print("Running Monte Carlo experiment grid...")
    run_batch()
    print("Running sensitivity analysis (includes per-weight and per-component sweeps)...")
    run_sensitivity()
    print("Running CCTS threshold calibration...")
    run_trust_calibration()
    print("Running targeted CCTS-evasive command containment experiment...")
    run_evasive_acceptance()
    print("Running false-command trajectory analysis...")
    run_false_command_trajectory_analysis()
    print("Running 3D validation experiments...")
    run_validation3d()
    print("Running nonlinear-attitude quadrotor validation experiments...")
    run_quadrotor_validation()
    print("Running secure re-handover stress tests...")
    run_rehandover_stress()
    print("Running re-handover liveness analysis...")
    run_rehandover_liveness()
    print("Generating figures...")
    make_all_plots()
    print("Generating tables and LaTeX result text...")
    make_all_tables()
    print("Writing statistical summary...")
    write_statistical_summary()
    print("Compiling paper PDF if a TeX compiler is available...")
    compile_paper_pdf()
    print("Writing reproducibility report...")
    write_reproducibility_report()
    print("\nDone. Compile the paper with:")
    print("  cd paper")
    print("  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex")
    print("If main.pdf is open in a viewer, use:")
    print("  pdflatex -jobname=main_revised main.tex && bibtex main_revised && pdflatex -jobname=main_revised main.tex && pdflatex -jobname=main_revised main.tex")
    print("If main_revised.pdf is also open, use:")
    print("  pdflatex -jobname=main_revised_latest main.tex && bibtex main_revised_latest && pdflatex -jobname=main_revised_latest main.tex && pdflatex -jobname=main_revised_latest main.tex")


def compile_paper_pdf() -> None:
    """Compile paper/main.tex when pdflatex and bibtex are available."""

    import os
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    miktex_bin = Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64"
    env = os.environ.copy()
    if miktex_bin.exists():
        env["PATH"] = str(miktex_bin) + os.pathsep + env.get("PATH", "")
    pdflatex = shutil.which("pdflatex", path=env.get("PATH", ""))
    bibtex = shutil.which("bibtex", path=env.get("PATH", ""))
    if not pdflatex or not bibtex:
        print("  Skipping PDF compile: pdflatex/bibtex not found.")
        return
    def run_sequence(jobname: str) -> None:
        tex_cmd = [pdflatex, "-interaction=nonstopmode", "-halt-on-error"]
        if jobname != "main":
            tex_cmd.append(f"-jobname={jobname}")
        tex_cmd.append("main.tex")
        commands = [
            tex_cmd,
            [bibtex, jobname],
            tex_cmd,
            tex_cmd,
        ]
        for cmd in commands:
            subprocess.run(cmd, cwd=paper_dir, env=env, check=True)

    for jobname in ["main", "main_revised", "main_revised_latest"]:
        try:
            run_sequence(jobname)
            break
        except subprocess.CalledProcessError as exc:
            if jobname == "main_revised_latest":
                raise
            next_jobname = "main_revised" if jobname == "main" else "main_revised_latest"
            print(f"  {jobname}.pdf compile failed ({exc}); retrying as {next_jobname}.pdf.")
    complete_tex = paper_dir / "main_complete.tex"
    if complete_tex.exists():
        complete_commands = [
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main_complete.tex"],
            [bibtex, "main_complete"],
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main_complete.tex"],
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main_complete.tex"],
        ]
        for cmd in complete_commands:
            subprocess.run(cmd, cwd=paper_dir, env=env, check=True)
    supp_dir = root / "supplementary"
    supp_tex = supp_dir / "supplementary.tex"
    if supp_tex.exists():
        for _ in range(2):
            subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"],
                cwd=supp_dir,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
