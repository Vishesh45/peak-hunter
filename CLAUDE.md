# Peak Hunter: notes for Claude Code

## What this project is
Portfolio project by Vishesh Patel. Ontario's biggest electricity users (Class A) pay a
Global Adjustment charge split by their share of demand in the province's 5 peak hours of
each base period (1 May to 30 April; at most one peak hour per calendar day). Peak Hunter
decides which summer afternoons a factory should shut down (5 MW, a budget of N shutdowns,
$12,000 lost production each) and measures the dollars saved against a simple calendar rule.

## How Vishesh wants help
- He is learning. Explain from zero: a simple definition first, then a worked example.
- He builds things himself in VS Code, Jupyter and Power BI Desktop; Claude Code is his
  checker. Prefer explaining and checking his work over rewriting it, unless he asks.
- Never invent numbers. Every figure must come from the data or from `scripts/verify_claims.py`.
- Public data only (IESO reports-public.ieso.ca, Environment and Climate Change Canada).
  Never use employer data.

## Layout
- `data/raw/` raw IESO and weather CSVs (inputs). `data/processed/` built tables (parquet).
- `data/csv/` CSV copies of the main tables for Excel / Power BI.
- `src/peakhunter/` the pipeline: build -> truth -> economics -> pipeline -> inference -> emissions -> report.
- `scripts/verify_claims.py` checks 98 documented numbers. `tests/` 25 unit tests.
- `notebooks/00_setup_check.ipynb` first-run check.

## Commands (Windows PowerShell, from the project folder)
- Set up once: `python -m pip install -r requirements.txt`
- Tests: `$env:PYTHONPATH="src"; python -m pytest tests -q`  -> expect `25 passed`
- Check numbers: `$env:PYTHONPATH="src"; python scripts\verify_claims.py` -> expect `all claims verified`
- Rebuild everything: `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`
- Do not run `peakhunter.download` unless asked: the raw data is already here.

## Headline numbers (budget 3 shutdowns)
Optimal stopping $61,201/yr vs calendar rule $35,984/yr (1.70x); catches 1.62 of 5 peaks.
Model typical error 431 MW; typical gap between 5th and 6th peak day 133 MW.
Clearest statistically at 2 shutdowns (p = 0.007); at 3, p = 0.110; at 7+ no advantage.
