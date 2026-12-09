# H1BCompass: Sponsorship Likelihood & Employer Insight Tool

H1BCompass uses public DOL LCA disclosure data to show an employer's past H-1B filings and to estimate how likely the employer is to file again next year. It compares a naive "filed last year" baseline with Logistic Regression, Random Forest and XGBoost, using a time-based test, and shows everything in a Streamlit dashboard.

## Project structure

```
h1bcompass/
├── config.py                 paths and settings
├── run_pipeline.py           runs every step in order
├── requirements.txt
├── data/
│   ├── raw/                  put the LCA files here (.csv or .xlsx)
│   └── processed/            created by the pipeline
├── outputs/                  metrics, predictions, model, EDA charts
├── src/
│   ├── data_prep.py          cleaning + employer name matching     (Akhila)
│   ├── eda.py                charts and summary tables             (Meghana)
│   ├── features.py           feature engineering                   (Meghana)
│   ├── models.py             baseline, ML models, evaluation       (Anuja)
│   ├── assistant.py          Research assistant: routing, evidence, uncertainty, guardrails, grounding check, evaluation
│   ├── usability.py          Summarises the timed user study
│   ├── rag.py                RAG assistant: knowledge base, retriever, generator, evaluation
│   └── make_sample_data.py   synthetic data for testing only
└── app/
    └── app.py                Streamlit dashboard + Ask H1BCompass tab (Jelciya)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

Use either source and put the files in `data/raw/`:

- Kaggle: https://www.kaggle.com/datasets/zongaobian/h1b-lca-disclosure-data-2020-2024
- DOL OFLC: https://www.dol.gov/agencies/eta/foreign-labor/performance (LCA Programs, FY2020 to FY2024)

The loader finds the fiscal year by itself. It uses a `YEAR`/`FISCAL_YEAR` column if there is one, otherwise a single year in the file name (for example `LCA_Disclosure_Data_FY2023.xlsx`), and otherwise the received date (the fiscal year runs from October to September).

## Run

```bash
python run_pipeline.py            # real data in data/raw
streamlit run app/app.py          # open the dashboard
```

To test everything before the real data is ready, run:

```bash
python run_pipeline.py --sample
```

This writes a synthetic file into `data/raw/`. **Delete that file before running on the real data,** and do not put synthetic numbers in the report.

Each step can also run on its own: `python -m src.data_prep`, `python -m src.eda`, `python -m src.features` and `python -m src.models`.

## Run in Google Colab

Upload `h1bcompass.zip` to Colab, paste `colab_run.py` into one cell and run it. It downloads the real Kaggle data, runs every step and prints `outputs/paper_numbers.md`.

## Numbers for the paper

`python -m src.paper_numbers` (also the last pipeline step) writes:
- `outputs/paper_numbers.md`: data counts, persistence, setup, metrics with bootstrap 95% CIs, McNemar p-values against the baseline, and top features
- `outputs/results_table.tex`: an IEEE results table with the measured values

## Method

| Step | What happens |
|---|---|
| Cleaning | Keep only H-1B filings, drop duplicate case numbers, annualize wages (hour/week/bi-weekly/month to year), map wage levels I-IV to 1-4, take the 2-digit SOC group |
| Name matching | Uppercase the name, drop punctuation, the "dba" part and legal suffixes (Inc, LLC, Corp...), and merge plural forms (TECHNOLOGIES becomes TECHNOLOGY). For example, "ABC Technologies, Inc." and "ABC TECHNOLOGY" become one employer. |
| Unit of analysis | One row per employer per target year t, for every employer that filed before t |
| Label | 1 if the employer filed at least one H-1B LCA in year t |
| Features (years before t only) | Filings in t-1/t-2/t-3, total past filings, years active, consistency, years since first/last filing, 3-year trend, 1-year growth, median wage, mean wage level, number of occupations and states, certification rate, main SOC group, main state |
| Split | Train on target years before the test year (for example 2021-2023), test on the latest year (2024) |
| Threshold | Chosen on the last training year to maximise F1. The test year is never used for tuning. |
| Metrics | Precision, Recall, F1, ROC-AUC |
| Forecast | The best model (by F1) is refit on all labelled years and scores the next fiscal year for the dashboard |

## Outputs

| File | Contents |
|---|---|
| `outputs/metrics.json` / `metrics.csv` | Test-year results for every model and the baseline |
| `outputs/test_predictions.csv` | Test-year scores for each employer, for error analysis |
| `outputs/feature_importance.csv` | Feature importance of the best model |
| `outputs/forecast.csv` | Next-year likelihood for each employer |
| `outputs/eda/` | Report charts (filings by year, concentration, persistence, wages, occupations and states) and tables |

## Limitations

- An LCA is the first step of the H-1B process. It is not an approved petition or a lottery selection.
- Rule-based name matching can still miss some variants or merge different companies. Check the `name_variants` column for large employers.
- The model cannot score employers with no past filings.
- Policy changes (lottery rules, fees) are not in the history and can shift behaviour.


## RAG assistant (Ask H1BCompass)

`src/rag.py` adds a Retrieval-Augmented Generation assistant. It runs as the last pipeline step, and you can also run it on its own with `python -m src.rag`.

| Stage | How it works |
|---|---|
| Knowledge base | The processed tables become short text records ("cards"): one per employer (filings by year, wages, top occupations and states, forecast score), one per fiscal year, one per state and one per occupation. They are saved to `outputs/rag_docs.parquet`. |
| Retrieval | Hybrid TF-IDF with cosine similarity: word 1-2 grams on the full card, plus character 3-5 grams on names, so typos and partial names still match. Matches on a fiscal year, a state (code or full name) or an exact employer name get a score boost. |
| Generation | If `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set, an LLM answers using **only** the retrieved cards and cites them as [1], [2]... Set `RAG_MODEL` to choose the model. With no key, or if the call fails, the assistant answers extractively by showing the best matching records, so it always works offline. |
| Evaluation | `python -m src.rag --eval` asks 300 auto-generated questions about known employers, typed the way users type (lowercase, no "Inc/LLC", sometimes a typo), and reports Hit@1, Hit@5 and MRR in `outputs/rag_eval.json`. |

```bash
python -m src.rag --ask "How many H-1B LCAs did Microsoft file in 2023?"
pip install anthropic   # or: pip install openai   (only needed for LLM answers)
```

In the dashboard, use the **Ask H1BCompass** tab. The retrieved records are always shown under "Retrieved records", so every answer can be checked against the data.

The assistant only knows what is in the LCA data. Its answers describe past filings and model estimates, not sponsorship decisions or visa outcomes.


## Research assistant (trustworthy AI layer)

`src/assistant.py` is the assistant that the dashboard's **🧭 Research assistant** tab uses.

| Feature | How it works |
|---|---|
| Question routing | Each question is treated as a lookup, comparison, trend, top-employers (by state, occupation or year) or out-of-scope question. |
| Evidence first | Answers are written from the processed tables. Every fact is a numbered evidence item [E1], [E2]... with its source table, shown under **Evidence**. |
| Employer matching | Typo-tolerant matching, with the match score shown. A weak match makes the assistant ask the user to confirm instead of guessing. |
| Uncertainty | Evidence strength (Strong / Moderate / Limited), small-sample and name-merge warnings, "did not file last year" flags, and how often similar model scores were right on the held-out year. |
| Calibrated probabilities | Isotonic calibration fitted on the last training year (never the test year), so "80%" really means about 80%. The Brier score and a reliability chart are in the dashboard. |
| Optional AI wording | With `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` set (and `pip install anthropic` or `openai`), an LLM rewrites the verified draft. The **grounding check** rejects any rewrite that contains a number not found in the evidence. |
| Guardrails | Questions about visa approval, the lottery, green cards, OPT rules or legal advice are declined and pointed to the DSO, an attorney or uscis.gov, while still showing what the records say. |
| Evaluation | `python -m src.assistant --eval` reports lookup accuracy (exact and typo names), comparison accuracy, guardrail recall and false-refusal rate, grounding rate and calibration. Results go to `outputs/assistant_eval.json`, and `outputs/final_results.md` collects every number for the paper and the video. |

```bash
python -m src.assistant --ask "Compare Infosys vs Accenture"
python -m src.assistant --ask "Top employers for data scientists in Texas"
```

## Customer value: timed user study

See `docs/usability_study.md`. Run the 3 tasks manually and with H1BCompass, record the results in `docs/usability_results.csv`, then run `python -m src.usability`. The summary is added to `outputs/final_results.md` on the next pipeline run.

## Demo

`docs/demo_script.md` has the step-by-step demo for the final video.
