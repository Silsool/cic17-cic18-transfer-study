# Assistant context

Read [NOTES.md](NOTES.md) first: it summarizes the study, the code, current results, methodology risks and the plan.
Then follow [docs/ANALYSIS_ROADMAP.md](docs/ANALYSIS_ROADMAP.md) for the current step.

- Data and results are local only (`data/`, `artifacts/`, sibling `binary_baseline_results/`); never commit them.
- Do not retrain or overwrite frozen artifacts; use a new artifact directory for changed settings.
- Run `python -m unittest discover -s tests -v` after code changes.
- Keep NOTES.md current when results or plans change.
