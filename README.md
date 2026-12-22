# Garmin Analytics

A personal physiological monitoring app built on my own Garmin watch data: anomaly detection, sleep analysis, training analysis, and an LLM running coach. Python end to end, deployed serverless on AWS.

**Live demo:** http://garmin-anomaly-frontend-mathisdurand-2026.s3-website.eu-west-3.amazonaws.com/index.html (anomaly explorer, sleep, training; the coach runs locally for now)

![Home page](docs/screenshots/home.png)

## Why this project

I wanted one project where the data is mine, messy and small, so that every modelling choice has to be justified. It is also a way to practise the whole chain: extraction, features, models, experiment tracking, API, cloud deployment, tests, CI, scheduling, monitoring, and an evaluated LLM agent.

It is deliberately honest about its limits: a single user, a few hundred days of data, no ground truth for anomalies. Some results are weak, the data might not be 100% precise, but I acknowledge them and tried to find solutions.

## What it does

| Section | Question | Approach |
|---|---|---|
| **Anomalies** | Which days looked unusual physiologically, and why? | Isolation Forest on daily aggregates vs. an autoencoder on raw intraday signals, tracked in MLflow |
| **Sleep** | Can daytime activity and stress explain the sleep score? | Ridge regression vs. Random Forest vs. median baseline, temporal cross-validation |
| **Training** | How does training load relate to the following night? | Daily aggregation of ~700 activities, Spearman correlation, placebo test, OLS |
| **Coach** | What should I run tomorrow? | LLM agent with tool calling on my data and RAG on running-science papers, with a three-level evaluation |
| **Pipeline** | Does it stay up to date without me? | Scheduled run every day at 21:00: extraction, scoring, upload, alarm on failure |

![Anomaly explorer](docs/screenshots/anomaly.png)

## Architecture

```mermaid
flowchart LR
    G[Garmin Connect] -->|garminconnect| E[Extraction]
    E --> DB[(SQLite)]
    DB --> F[Features and models]
    F -->|MLflow tracking| M[(MLflow)]
    F --> J[Precomputed JSON]
    J --> S3[(S3 data bucket)]
    S3 --> L[Lambda + FastAPI<br/>via Mangum]
    L --> A[API Gateway]
    A --> W[Static site<br/>S3 website]
    DB --> C[Coach<br/>local, Gemini]
```

Key design choices:

- **Precompute, don't compute on request.** Models run locally; the API only serves JSON (scores, explanations, raw series). No model, no PyTorch, no database in the Lambda, so it stays small, cheap and inside the AWS free tier.
- **Serverless, no EC2/RDS.** Lambda (Python 3.11, 256 MB) behind an HTTP API with one catch-all route, so new endpoints need no gateway change.
- **Simple freshness mechanism.** The update scripts upload the new JSON to S3 and force a Lambda cold start.

| | Local | Production |
|---|---|---|
| Data | SQLite (`data/garmin_data.db`) | JSON files in S3 |
| Models | PyTorch / scikit-learn, MLflow | Frozen, scores precomputed |
| API | `uvicorn src.api:app` | Lambda + API Gateway |
| Frontend | Static HTML | S3 static website |
| Coach | Terminal, SQLite + FAISS index | Not deployed yet |

## Data

Extracted with the unofficial `garminconnect` library into SQLite (daily summaries, activities, and a long-format intraday time series).

- Daily summaries since October 2023 (steps, heart rate, stress, body battery, sleep, load, VO2max, intensity minutes).
- ~700 activities.
- **Intraday signals are only available for a rolling recent window** (Garmin's API limit), roughly since March 2026. This caps the anomaly models at a few hundred days.

## Anomaly detection

Two models on the same days, to compare a simple method with a deep one on small data.

- **Isolation Forest** on 16 daily features (mean, std, min, max of heart rate, stress, body battery, respiration). Explanation: which features deviate most (z-scores).
- **Autoencoder** (PyTorch, 1152 → 128 → 16 → 128 → 1152) on each day resampled to a 5-minute grid, 4 channels, 288 steps. Anomaly score = reconstruction error; explanation: error per channel.
- Days with too many missing values (more than 400 of 1152) are dropped; chronological train/validation split, normalisation fitted on train only.
- Everything is tracked in MLflow; scores are precomputed per day.

**Retraining (v1 → v2, 203 days):** validation loss 0.435 → 0.406 ± 0.005 (5 seeds, fixed validation set = last 30 days). Rankings are stable between versions (Spearman 0.93 for Isolation Forest, 0.95 for the autoencoder). Agreement between the two models stays low (0.17 → 0.31).

**Example:** <ANOMALY_EXAMPLE: date, what the models flagged (e.g. respiration channel), and what actually happened that day>.

![Anomaly day detail](docs/screenshots/anomaly_day.png)

**Limits.** No ground truth: I started a daily journal of context labels (hard workout, short night, alcohol...) to evaluate later. The autoencoder overfits quickly with ~100 training days. The validation set (30 days) is too small to measure agreement between models reliably, so I stopped tuning it rather than chase the metric.

## Sleep

Predict the sleep score of the night following day D from that day's activity and stress features (night D → D+1 alignment checked explicitly).

- ~820 nights; 16 base features (+ EMA and load-ratio variants tested).
- Models compared with temporal cross-validation (5 folds) against a median baseline.
- **Result: a small but consistent gain.** The sleep score is predicted 5 to 7 % better than the median baseline on all 5 folds, for all 4 models. The final model is Ridge on the 16 base features (alpha 100, validation MAE 8.89 vs 9.34 for the median baseline, R² ≈ 0.08). Random Forest overfits and does not beat Ridge.
- Main drivers (stable across Ridge and Random Forest): average stress and body battery drained.
- **Sleep stages carry little signal** once nights with impossible zero values (REM, awake, deep) are excluded. I kept the minimal version for the sleep section rather than add clustering or SHAP on weak signal.

## Training

Activities are aggregated per day (sessions, duration, distance, load) and linked to the following night.

- Spearman correlation between day D load and the sleep score of night D → D+1: **-0.25**; sleep duration: about 0.
- A placebo check (load vs. the night *before*) gives +0.09, which supports a real next-night effect rather than a calendar artefact.
- OLS with previous night and weekday: **-2.8 points of sleep score per +100 load** (95 % CI [-3.9, -1.8], R² 0.06).

A small effect, statistically clear, nowhere near a full explanation of sleep.

## Coach (LLM agent with RAG)

A personal running coach for terminal use. It answers questions such as "what should I run tomorrow?" using my own data and published research, and states what it does not know.

![Coach](docs/screenshots/coach.png)

**Agent.** Gemini (`gemini-3.5-flash-lite`) with two tools in a loop capped at 5 rounds:

- `get_recent_training`: load over 7 days vs. usual weekly load, last hard session, recent sessions and sleep.
- `search_literature`: top-5 excerpts from a small corpus of open-access papers (source and pages returned for citation).

The system prompt enforces rules the evaluation exposed: cite `(source, pages)` exactly as returned, say when the excerpts do not cover the question, never transfer a conclusion from one training condition to another, never present a load ratio as an injury risk.

**RAG.** 3 papers (Oliveira 2024 meta-analysis on polarized training, Stöggl & Sperlich 2015, Haugen et al. 2022), cleaned and split into 205 chunks (about 1000 characters, 150 overlap, cut at sentence ends). `gemini-embedding-001` (768 dimensions, normalised, query/document task types) with an exact FAISS inner-product index.

**Evaluation** (details in [`eval/RESULTS.md`](eval/RESULTS.md)):

| Level | What is measured | Result |
|---|---|---|
| Retrieval | 10 hand-written questions, labelled with source and pages | Embeddings: hit@1 7/10, hit@3 10/10, MRR 0.85. BM25 baseline (stop words removed): MRR 0.39 |
| Tool routing | 12 cases × 3 runs, required/forbidden tools per case | 27/36 correct (research 9/9, own data 9/9, mixed 6/9, general 3/9) |
| Citations | Every cited `(source, pages)` must come from the logged search results | 86 citations, 2 invalid (after prompt rules; 6 of 74 before) |

**Limits, stated plainly.**

- The citation check validates *format*, not *content*. Reading answers showed a body-mass loss attributed to polarized training when the source describes condensed high-intensity training, and a passage on lactate transporters presented as the definition of "lactate shuttle" (a topic absent from the corpus). Measuring faithfulness at scale would need an LLM judge calibrated on a small hand-labelled set; not done.
- 10 retrieval questions saturate at k=3, so configurations can no longer be compared. Labels for two questions were completed after seeing the embedding results, which favours embeddings.
- Routing: `get_recent_training` is never called on "how much can I increase my training load", and general definitions still trigger a search. The labels were changed after a first run, so 22/36 (first labels) and 27/36 are not comparable.
- Runs are non-deterministic and there are only 3 per case: the improvement after the prompt rules cannot be attributed with certainty.
- Tables in two papers are unreadable after extraction, figures are missing, and article end matter is still in the text.
- **Not deployed.** A public live coach would need Gemini paid services for users in the EEA and a spending cap; options are a replay mode or a capped live mode.

## Engineering

- **Tests and CI:** pytest suite (database, sleep and anomaly features, split and normalisation, API with a fake S3, training aggregation, coach tools) and ruff, run on every push by GitHub Actions.
- **Infrastructure as code:** Terraform in `infra/`. The data bucket is imported and applied; the frontend bucket import and automatic OIDC deployment are not finished.
- **Scheduling:** `run_pipeline.py` runs daily at 21:00 (extraction, activities, scores, sleep, training, upload, cold start).
- **Monitoring:** a CloudWatch alarm with SNS notification on failure. Minimal on purpose; no freshness check.
- **Experiment tracking:** MLflow with a SQLite backend; models reloaded by run id.

## Decisions and lessons

- **A baseline before a neural network.** With ~100 usable days, I added Isolation Forest before the autoencoder and compared them instead of presenting the deep model as the obvious choice.
- **Median baseline everywhere.** Sleep models are judged against "predict the median", which is a stronger reference than the mean (MAE 9.34 vs 9.66).
- **Chronological splits only.** Daily data is autocorrelated; random shuffling would leak.
- **Stop when the metric cannot be measured.** Model agreement with 30 validation days is noise; documenting that was better than tuning it.
- **Evaluate the agent, not just the answers.** Retrieval, tool routing and citations are separate failure modes with separate checks, and the prompt rules were written from observed failures.
- **Hand-labelled evaluation as a reference.** A small, manually checked set is the calibration point for any automatic judge at scale.

## Running it

```bash
pip install -r requirements.txt
python backfill.py                                  # extract Garmin data into SQLite
python -m src.anomaly.update_scores                 # refresh anomaly scores
python -m src.sleep.update_sleep                    # refresh sleep results
uvicorn src.api:app --reload                        # local API
pytest && ruff check                                # tests and lint
python -m src.coach.agent                           # coach demo questions
```

Garmin credentials and the Gemini API key go in a `.env` file (not committed). The paper corpus is not redistributed: see `corpus/corpus_manifest.csv`.

## Roadmap

- Coach on the web: tools reading the S3 JSON instead of SQLite, per-activity tools, a chat page, a replay or capped live demo.
- Finish Terraform (frontend bucket, OIDC deployment) and add freshness monitoring.
- More papers (5 km to marathon plans, tapering, load progression), generated evaluation questions, an LLM judge calibrated on the hand-labelled set.
- MCP server exposing the tools; evaluation of anomalies against the daily journal.