.PHONY: experiments figures paper supplementary tests check-artifacts clean

PYTHON ?= python

experiments:
	$(PYTHON) experiments/generate_all_results.py

figures:
	$(PYTHON) analysis/plot_results.py
	$(PYTHON) analysis/make_tables.py
	$(PYTHON) analysis/reproducibility_report.py

paper:
	$(PYTHON) -c "from experiments.generate_all_results import compile_paper_pdf; compile_paper_pdf()"

supplementary:
	@echo "Compile supplementary/supplementary.tex."
	cd supplementary && pdflatex supplementary.tex && pdflatex supplementary.tex

tests:
	$(PYTHON) -m pytest tests

check-artifacts:
	$(PYTHON) tools/check_artifacts.py

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['results/csv','results/figures','results/tables','paper/figures','paper/tables']]; [pathlib.Path(p).mkdir(parents=True, exist_ok=True) for p in ['results/csv','results/figures','results/tables','paper/figures','paper/tables']]"
