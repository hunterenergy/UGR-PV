# UGR-PV

Experiments for *Knowledge Utility Evaluation and Selective Adoption in Large Language Model-Based Photovoltaic Power Forecasting*.

The model forecasts 24 hours of power from a 168-hour history and weather forecasts. An item couples a short description with a rule for matching historical observations. A ranker picks one item. If fewer than two of five comparisons favor it, the forecaster uses a fixed historical profile without the item prompt. The experiments separate the effects of historical matching, ranking, text and fallback.

## Repository guide

- [results/](results/) holds the 17 CSV files used in the paper and supplement. The table below links to each file.
- [src/](src/) contains the data loaders, forecasters, scoring rules, evaluation scripts and plotting code.
- [knowledge/knowledge.json](knowledge/knowledge.json) contains the 87 items read by the model. The CSV inventory adds the matching rules and prompt text.
- [requirements.txt](requirements.txt) lists the training dependencies. Run all commands from the repository root.

## Results by experiment

AU, CN and RO denote Australia, China and Romania. The 904 site-days in period D comprise 543 in AU, 142 in CN and 219 in RO. Each seed repeats the same days. `seen` means the site was represented in training. `held` and `loso` mark within-region leave-one-site-out tests. Regional means give each site equal weight. The scripts write new outputs to separate directories, so a rerun leaves [results/](results/) intact.

| File | Rows | What it contains | Paper |
|---|---:|---|---|
| [knowledge_profiles.csv](results/knowledge_profiles.csv) | 87 | One row per item with its source, condition, description, matching rule and exact prompt suffix. The suffix contains a line break. | Notes 1–2 |
| [baseline_errors_and_intervals.csv](results/baseline_errors_and_intervals.csv) | 340 | Site and regional errors, seed variability and paired daily loss intervals for UGR-PV minus each comparator. R and S are the two settings in Table S1. Shared rows apply to both. | Tables 2, 5, S1–S3 |
| [irradiance_temperature_fits.csv](results/irradiance_temperature_fits.csv) | 10 | Fitted GHI-T coefficient, training days, hours and source stations for each regional fit and held-out fold. | Tables 2, 5, S3 |
| [internal_errors.csv](results/internal_errors.csv) | 200 | Errors, standard deviations, calibration percentiles, adoption and harm rates by site and region for the input, selection, ablation and transfer experiments. | Tables 2–5, S2 |
| [internal_changes.csv](results/internal_changes.csv) | 30 | Relative error reductions, computed as 100 × (second − first) / second before rounding, and the share of the total RMSE reduction due to fixed fusion. | Sections 5.1, 5.2, 5.4 |
| [internal_intervals.csv](results/internal_intervals.csv) | 36 | Paired 95% intervals for daily MSE and MAE differences, first method minus second. Both this file and the baseline intervals use unscaled losses. | Table S3 |
| [fallback_decisions.csv](results/fallback_decisions.csv) | 6 | Counts, mean top-item minus fixed-profile MSE × 10⁵ and top-item win rates, grouped by adoption or fallback. | Table S3, Fig. 3 |
| [summary.csv](results/summary.csv) | 12 | Regional averages over seeds for the eight-candidate model and three ablations. Includes ranking accuracy, decision quality, controls and the offline oracle. | Tables 4, S4 |
| [diagnostics.csv](results/diagnostics.csv) | 44 | Seed-level metrics behind the regional summary, including ranking, noisy scores, reversed decisions and single-vote controls. | Table S4 |
| [labels_B.csv](results/labels_B.csv) | 44 | Distributions of the ranking targets in period B, including relative and standardized scores and gains over the two references. | Table S4 |
| [matched_text.csv](results/matched_text.csv) | 3 | Prompt effects at identical numerical profiles. Positive differences mean higher error with the prompt. MSE differences and intervals are scaled by 10⁵, MAE by 10³. | Section 5.1, Table S4 |
| [ridge_C.csv](results/ridge_C.csv) | 33 | Single-vote ridge control at three calibration percentiles per seed. Includes the criterion in C, the selected setting and the corresponding errors in D. | Table S4 |
| [conditions.csv](results/conditions.csv) | 381 | Forecast errors by light level, irradiance ramp, season, month, hour and lead. Includes bias, power-limit excursions and daily energy errors in equivalent full-load hours. | Table S5 |
| [condition_thresholds.csv](results/condition_thresholds.csv) | 7 | Per-site ramp cutoffs in W/m², calculated as the median daily maximum absolute hourly change in forecast irradiance during A-fit. | Table S5 |
| [figure2.csv](results/figure2.csv) | 10 | Item, predicted and realized utility, votes and decision for each of five seeds on two Z2 dates. The hourly curves come from the baseline replay. | Fig. 2, Section 6 |
| [figure3_votes.csv](results/figure3_votes.csv) | 24 | Counts, top-item minus fixed-profile MSE × 10⁵ and win rates for 0–5 votes. The two grouped rows per region summarize those same votes. Count each decision once. | Fig. 3 |
| [sensitivity.csv](results/sensitivity.csv) | 24 | Mean and standard deviation of errors, adoption and harm rates for 4, 8 and 16 candidates and for the five decision settings at 8 candidates. | Figs. 4, S1, S2 |

The files use UTF-8 with a byte order mark. Read them with a CSV parser, for example `pandas.read_csv("results/internal_errors.csv", encoding="utf-8-sig")`. Empty fields mark quantities that do not apply. In the selection files, `0` is the no-knowledge forecast and `F` is fixed fusion. The gain in `figure2.csv` uses fixed minus top, the reverse of the loss difference in `figure3_votes.csv`.

### Redraw the summary figures

With NumPy and Matplotlib installed, the following command draws Figs. 3, 4, S1 and S2 from the published CSV files on a CPU. It writes four PDFs to `figures/`. No training data or model weights are needed.

```bash
python src/paper_figures.py --summaries-only --analysis results
```

Fig. 2 requires the hourly forecasts in `baseline_results/R.json` from step 3 below. Once available, run `python src/paper_figures.py --analysis results` to draw all five figures.

## Quick start

Run from the repository root with Python 3.12. The training environment used an NVIDIA RTX PRO 6000 (96 GB), CUDA 12.8 and bfloat16. GPU memory consumption was not logged. For a CPU check install a CPU build of PyTorch and the other dependencies. Full training requires a CUDA device with bfloat16 support.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python src/run_extra.py --plan
python src/fetch_data.py
python src/load_data.py
```

On Windows activate with `.venv\Scripts\Activate.ps1`. Supply the two local model directories below before the smoke test. For a short test use `python src/run_extra.py --smoke --regions CN`. It uses an E5 encoder, the Llama tokenizer and a small temporary CPU forecaster. It deletes the test outputs when finished. It does not produce paper results.

## Data and model access

The fetcher checks the input files against the study versions. The original providers distribute the records. Follow their terms, including attribution and noncommercial restrictions where applicable. No raw records, trained weights or prediction caches are bundled.

| Dataset | Files and access | Site-days in period D |
|---|---|---:|
| Australia, Z1–Z3 | [GEFCom2014 supplementary archive](https://ars.els-cdn.com/content/image/1-s2.0-S0169207016000133-mmc1.zip), solar Task 15 → `data/solar.csv.gz` | 181 per site |
| China, Hebei | [Station files](https://github.com/zhy76969-afk/regional-pv-power-dataset), `station01.csv` and `station04.csv` in `data/pv_real/` | 71 per site |
| Romania, systems a and b | [Inverter and forecast files](https://github.com/upb-nlp/PV-Generation-Dataset), `site_a/site_a_hourly_weather.csv`, `site_b/site_b_hourly_weather.csv`, `archived_forecasts/site_a_and_b_lead1.csv` → `data/pv_real/a.csv`, `b.csv`, `met.csv` | 124 and 95 |

If the publisher blocks automatic retrieval, download the competition archive from the [source article](https://doi.org/10.1016/j.ijforecast.2016.02.001) and run `python src/fetch_data.py --australia-zip /path/to/archive.zip`. The other files can also be placed manually. See `src/fetch_data.py` for the file identifiers and checksums.

Download the original base checkpoints under their providers’ terms. Use the **base** Llama model. Keep the Hugging Face directory structure with a single `model.safetensors`, configuration and tokenizer files including the E5 vocabulary. Place them as follows.

- `models/llama/` — [Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) ([ModelScope mirror](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B)). Obtain the necessary model access first.
- `models/e5/` — [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2).

Training verifies the two weight files against `BASE` and `E5` in `src/run_ab.py`. A repackaged file can differ even if its tensors are equivalent. The model loaders use local files only.

## Complete run

**1. Fit predictors once.** The first command trains the full and ablated forecasters and all within-dataset leave-one-site-out folds. The second trains the external models for both settings in Table S1. The two commands are independent.

```bash
python -u src/run_extra.py --run
python src/train_baselines.py --device cuda
python src/run_extra.py --verify
```

Both training commands accept `--regions AU CN RO` or a subset. Complete all three before generating the full set of tables. Keep `extra_results/` and `baseline_weights/` for reuse. Rerun the same command to resume with the same settings. Use a fresh output location if source files, data or software change.

**2. Refit the scores locally.** Keep the same directory structure. The reported decision replay used PyTorch 2.11.0 (CPU execution), NumPy 2.3.5 and scikit-learn 1.9.0. Use a separate environment or switch versions after training. The local replay writes `extra_results/<region>/local_replay/` and leaves the original predictions intact.

```bash
python -m pip install torch==2.11.0 scikit-learn==1.9.0
python src/run_extra.py --rescore-local
python src/internal.py --root . --out analysis
python src/ranking.py --root . --out analysis/ranking
python src/sensitivity.py --root . --out analysis/sensitivity.csv
python src/conditions.py --root . --out analysis
python src/export_knowledge.py
python src/cost.py
```

**3. Replay the external models and draw the results.** The CPU replay used PyTorch 2.12.0 and XGBoost 3.2.0. It also fits the independent irradiance–temperature model. Reuse the downloaded inputs, baseline weights and decisions from step 2.

```bash
python -m pip install torch==2.12.0 xgboost==3.2.0
python src/replay_baselines.py
python src/paper_figures.py
```

**Fast path.** If you already have the complete local predictions, weights and decisions, skip training and the score refit. Run only the analysis command in the table below. For plots from existing summaries, see [Redraw the summary figures](#redraw-the-summary-figures). The repository uses local tensor operations and direct regression. No chat service, generation API or paid tokens are needed.

## Experiment index

Run the commands above once. The table shows which outputs to use when checking a particular result.

| Paper location | Experiment and entry point | Output or setting |
|---|---|---|
| Table 1, S1, Note 2 | `python src/load_data.py` checks the six chronological partitions at each site | A fit/validation, B early/late, C calibration, D evaluation. Window construction and dates in `src/load_data.py`. |
| Fig. 1, Notes 1–2 | `python src/export_knowledge.py` reproduces the 87-item inventory and its eight matching rules | `analysis/knowledge_profiles.csv`. See `src/knowledge.py`, `src/ab_pool.py`, `src/run_fusion.py`, `src/fusion_history.py` and `src/fusion_model.py` for filters, prompts and fusion. Figure 1 is a schematic. |
| Tables 2 and S2 | `src/train_baselines.py`, `src/replay_baselines.py` and `src/internal.py` | Persistence, SmallPatch, XGBoost, TinyTFT, TinyTimeXer, TimeXer-PV, GHI-T, no added input, fixed fusion and UGR-PV. See `baseline_results/R.json`, `S.json` and `analysis/internal_errors.csv`. |
| Table 3 | `src/internal.py` compares policies on the same windows at K = 8 | Profile alone, no added input, fixed fusion, highest cosine, uniform random, forced top and fallback. Random losses are expectations over all items. Harm is conditional on adoption, relative to either reference. |
| Table 4, S2 and S4 | `src/run_extra.py --run` produces `no_moe`, `no_ia3` and `no_state`. Use `src/internal.py` and `src/ranking.py` for the comparisons. | The first two retrain the predictor. The last reuses the K = 8 predictions and masks state in the scorer. Each variant is recalibrated. |
| Table 5, S2 | `held_1`, `held_2`, and in Australia `held_3`, generated in step 1 | One target at a time. Fit, historical library and calibration use source sites. The target supplies a week of power and weather forecasts at inference. See `analysis/internal_errors.csv` and `analysis/internal_changes.csv`. |
| Table S3 | `src/internal.py` and `src/replay_baselines.py` | `analysis/internal_intervals.csv`, `analysis/fallback_decisions.csv` and `baseline_results/baseline_errors_and_intervals.csv`. Paired daily MSE and MAE, 2,000 synchronized circular seven-day resamples. CSV differences are unscaled. |
| Table S4 | `src/ranking.py` | `analysis/ranking/` contains B labels, sign and ranking accuracy, score correlation, a linear ranker, score noise, a single ridge vote, boundary reversals, the observed-loss oracle and a matched-profile comparison of prompt effects. |
| Table S5 | `src/conditions.py` | `analysis/conditions.csv` and `analysis/condition_thresholds.csv` cover forecast daylight, ramps, seasons, months, lead hours, bias, daily energy errors and excursions beyond power limits. |
| Fig. 2 | `src/replay_baselines.py` and `src/ranking.py` | Z2 on 12 March and 8 May 2014. `R.json` contains the curves and `analysis/ranking/figure2.csv` gives score, selected item and realized utility by seed. |
| Fig. 3 | `src/sensitivity.py` | `analysis/figure3_votes.csv`. One top item per site-day and seed before fallback. Negative top-minus-fixed MSE favors that item. |
| Figs. 4, S1, S2 | `src/sensitivity.py` | `analysis/sensitivity.csv`. Nested K = 4, 8, 16, then forced adoption, P10, P20, P30 and fixed fusion with K = 8. All five data plots go to `figures/`. |
| Note 2 | `python src/cost.py` | Parameter counts, number of offline outputs and single-thread timing of the ranker on prepared features. Timing depends on hardware. |

## How to interpret the runs

Each region has its own model. Australia uses seeds 11, 22, 33, 44 and 55. China and Romania use 11, 22 and 33. A trains the forecaster. Both parts of B train the ranking and fallback models. C selects a common percentile for a given configuration with seed-specific cutoffs. D covers 904 site-days. D results were inspected while revising the decision rule and comparing baseline configurations. The reported comparisons are retrospective.

Setting R is used in the main tables. S tests a lower tree learning rate and smaller or shorter neural fits. XGBoost uses 20 trees of depth 2 in both. The settings were compared manually. Raw hourly outputs enter the metrics. The no-knowledge action suppresses both additional inputs to a predictor trained with mixed inputs. It does not train a separate predictor. The oracle uses observed outcomes only in the offline analysis.
