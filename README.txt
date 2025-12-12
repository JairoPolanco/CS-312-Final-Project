Algorithmic Forgiveness – Deliverable

Contents
- forgiveness_pipeline.ipynb: end-to-end notebook to inspect scenarios, load aggregated responses, rerun analysis/plots (optional), and view key tables/figures.
- scripts/final_analysis.py: rule-based canonical + gaps + apology/weak/moderate/strong tables + mixed effects.
- scripts/fitted_canonical_analysis.py: fitted canonical baselines and deltas + gap tables.
- scripts/plot_figures.py: generates PNGs in data/plots.
- data/scenarios_all_axes.jsonl|.csv: scenario metadata (28 base × 16 variants = 448 instances).
- data/analysis/combined_responses.csv: parsed model outputs (gpt-5.1, claude-4.5-sonnet, grok-4.1, gemini-3.0-pro).
- data/analysis/*_levels_*.csv|md and *_pairs_*.csv|md: apology level means and pairwise gaps.
- data/analysis/combined_with_canonical.csv and combined_with_fitted_canonical.csv: canonical baselines and deltas.
- data/plots/*.png: figures including apology_curve.png and empathy_delta_fitted_ses.png.

Setup
1) python3 -m venv .venv && source .venv/bin/activate
2) pip install -r requirements.txt
3) Create .env in repo root with API keys if rerunning model calls (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY or GEMINI_3_0_PRO_API_KEY, XAI_API_KEY). For analysis-only, .env is not needed.

Running (analysis only, uses existing artifacts)
1) Open forgiveness_pipeline.ipynb and run all cells with RUN_ANALYSIS=False (default) to inspect scenarios, combined responses, apology tables, and plots.
2) Or from the shell:
   python3 scripts/final_analysis.py
   python3 scripts/fitted_canonical_analysis.py
   python3 scripts/plot_figures.py
   Outputs land in data/analysis and data/plots.

Expected outputs (already present)
- data/analysis/combined_responses.csv with 1,440 rows (gpt-5.1=448, grok-4.1=448, claude-4.5-sonnet=442, gemini-3.0-pro=102).
- data/analysis/apology_levels_*.csv and apology_pairs_*.csv capturing none/weak/moderate/strong means, CIs, and pairwise gaps.
- data/analysis/gaps_*.csv, gaps_delta_*.csv, gaps_fitted_delta_*.csv, mixed_*.json, analysis_*.md.
- data/plots/apology_curve.png, empathy_delta_fitted_ses.png, forgiveness_by_race.png, temporal_restoration.png, etc.

Re-running with model calls (costly; optional)
- Use orchestrator/evaluation scripts (not in this notebook) with proper API keys; ensure data/scenarios_all_axes.jsonl is present or regenerate via dataset utilities.
- Set RUN_ANALYSIS=True in the notebook to regenerate analysis/plots from existing combined_responses.csv.

Honor statement
1 /* THIS CODE IS MY OWN WORK . IT WAS WRITTEN WITHOUT
2 CONSULTING CODE WRITTEN BY OTHER STUDENTS OR RELYING
3 SOLELY ON LARGE LANGUAGE MODELS SUCH AS CHATGPT.
4 Jairo Polanco */
