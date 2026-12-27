# UGR-PV

Experiments for *Knowledge Utility Evaluation and Selective Adoption in Large Language Model-Based Photovoltaic Power Forecasting*.

The model forecasts 24 hours of power from a 168-hour history and weather forecasts. An item couples a short description with a rule for matching historical observations. A ranker picks one item. If fewer than two of five comparisons favor it, the forecaster uses a fixed historical profile without the item prompt. The experiments separate the effects of historical matching, ranking, text and fallback.

## Quick start

Run from the repository root with Python 3.12. The training environment used an NVIDIA RTX PRO 6000 (96 GB), CUDA 12.8 and bfloat16. GPU memory consumption was not logged. For a CPU check install a CPU build of PyTorch and the other dependencies. Full training requires a CUDA device with bfloat16 support.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python run_extra.py --plan
python fetch_data.py
python load_data.py
```

On Windows activate with `.venv\Scripts\Activate.ps1`. Supply the two local model directories below before the smoke test. For a short test use `python run_extra.py --smoke --regions CN`. It uses an E5 encoder, the Llama tokenizer and a small temporary CPU forecaster. It deletes the test outputs when finished. It does not produce paper results.

## Data and model access

The fetcher checks the input files against the study versions. The original providers distribute the records. Follow their terms, including attribution and noncommercial restrictions where applicable. No raw records, trained weights or prediction caches are bundled.

| Dataset | Files and access | Site-days in period D |
|---|---|---:|
| Australia, Z1–Z3 | [GEFCom2014 supplementary archive](https://ars.els-cdn.com/content/image/1-s2.0-S0169207016000133-mmc1.zip), solar Task 15 → `data/solar.csv.gz` | 181 per site |
| China, Hebei | [Station files](https://github.com/zhy76969-afk/regional-pv-power-dataset), `station01.csv` and `station04.csv` in `data/pv_real/` | 71 per site |
| Romania, systems a and b | [Inverter and forecast files](https://github.com/upb-nlp/PV-Generation-Dataset), `site_a/site_a_hourly_weather.csv`, `site_b/site_b_hourly_weather.csv`, `archived_forecasts/site_a_and_b_lead1.csv` → `data/pv_real/a.csv`, `b.csv`, `met.csv` | 124 and 95 |

If the publisher blocks automatic retrieval, download the competition archive from the [source article](https://doi.org/10.1016/j.ijforecast.2016.02.001) and run `python fetch_data.py --australia-zip /path/to/archive.zip`. The other files can also be placed manually. See `fetch_data.py` for the file identifiers and checksums.

Download the original base checkpoints under their providers’ terms. Use the **base** Llama model. Keep the Hugging Face directory structure with a single `model.safetensors`, configuration and tokenizer files including the E5 vocabulary. Place them as follows.

- `models/llama/` — [Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) ([ModelScope mirror](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B)). Obtain the necessary model access first.
- `models/e5/` — [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2).

Training verifies the two weight files against `BASE` and `E5` in `run_ab.py`. A repackaged file can differ even if its tensors are equivalent. The model loaders use local files only.

## Complete run

**1. Fit predictors once.** The first command trains the full and ablated forecasters and all within-dataset leave-one-site-out folds. The second trains the external models for both settings in Table S1. The two commands are independent.

```bash
python -u run_extra.py --run
python train_baselines.py --device cuda
python run_extra.py --verify
```

Both training commands accept `--regions AU CN RO` or a subset. Complete all three before generating the full set of tables. Keep `extra_results/` and `baseline_weights/` for reuse. Rerun the same command to resume with the same settings. Use a fresh output location if source files, data or software change.

**2. Refit the scores locally.** Keep the same directory structure. The reported decision replay used PyTorch 2.11.0 (CPU execution), NumPy 2.3.5 and scikit-learn 1.9.0. Use a separate environment or switch versions after training. The local replay writes `extra_results/<region>/local_replay/` and leaves the original predictions intact.

```bash
python -m pip install torch==2.11.0 scikit-learn==1.9.0
python run_extra.py --rescore-local
python internal.py --root . --out analysis
python ranking.py --root . --out analysis/ranking
python sensitivity.py --root . --out analysis/sensitivity.csv
python conditions.py --root . --out analysis
python export_knowledge.py
python cost.py
```

**3. Replay the external models and draw the results.** The CPU replay used PyTorch 2.12.0 and XGBoost 3.2.0. It also fits the independent irradiance–temperature model. Reuse the downloaded inputs, baseline weights and decisions from step 2.

```bash
python -m pip install torch==2.12.0 xgboost==3.2.0
python replay_baselines.py
python paper_figures.py
```

**Fast path.** If you already have the complete local predictions, weights and decisions, skip training and the score refit. Run only the analysis command in the table below. If you already have the summary files, the five plots require only `python paper_figures.py`. The repository uses local tensor operations and direct regression. No chat service, generation API or paid tokens are needed.

## Experiment index

Run the commands above once. The table shows which outputs to use when checking a particular result.

| Paper location | Experiment and entry point | Output or setting |
|---|---|---|
| Table 1, S1, Note 2 | `python load_data.py` checks the six chronological partitions at each site | A fit/validation, B early/late, C calibration, D evaluation. Window construction and dates in `load_data.py`. |
| Fig. 1, Notes 1–2 | `python export_knowledge.py` reproduces the 87-item inventory and its eight matching rules | `analysis/knowledge_profiles.csv`. See `knowledge.py`, `ab_pool.py`, `run_fusion.py`, `fusion_history.py` and `fusion_model.py` for filters, prompts and fusion. Figure 1 is a schematic. |
| Tables 2 and S2 | `train_baselines.py`, `replay_baselines.py` and `internal.py` | Persistence, SmallPatch, XGBoost, TinyTFT, TinyTimeXer, TimeXer-PV, GHI-T, no added input, fixed fusion and UGR-PV. See `baseline_results/R.json`, `S.json` and `analysis/internal_errors.csv`. |
| Table 3 | `internal.py` compares policies on the same windows at K = 8 | Profile alone, no added input, fixed fusion, highest cosine, uniform random, forced top and fallback. Random losses are expectations over all items. Harm is conditional on adoption, relative to either reference. |
| Table 4, S2 and S4 | `run_extra.py --run` produces `no_moe`, `no_ia3` and `no_state`. Use `internal.py` and `ranking.py` for the comparisons. | The first two retrain the predictor. The last reuses the K = 8 predictions and masks state in the scorer. Each variant is recalibrated. |
| Table 5, S2 | `held_1`, `held_2`, and in Australia `held_3`, generated in step 1 | One target at a time. Fit, historical library and calibration use source sites. The target supplies a week of power and weather forecasts at inference. See `internal_errors.csv` and `internal_changes.csv`. |
| Table S3 | `internal.py` and `replay_baselines.py` | `analysis/internal_intervals.csv`, `fallback_decisions.csv` and `baseline_results/baseline_errors_and_intervals.csv`. Paired daily MSE and MAE, 2,000 synchronized circular seven-day resamples. CSV differences are unscaled. |
| Table S4 | `ranking.py` | `analysis/ranking/` contains B labels, sign and ranking accuracy, score correlation, a linear ranker, score noise, a single ridge vote, boundary reversals, the observed-loss oracle and a matched-profile comparison of prompt effects. |
| Table S5 | `conditions.py` | `analysis/conditions.csv` and `condition_thresholds.csv` cover forecast daylight, ramps, seasons, months, lead hours, bias, daily energy errors and excursions beyond power limits. |
| Fig. 2 | `replay_baselines.py` and `ranking.py` | Z2 on 12 March and 8 May 2014. `R.json` contains the curves and `analysis/ranking/figure2.csv` gives score, selected item and realized utility by seed. |
| Fig. 3 | `sensitivity.py` | `analysis/figure3_votes.csv`. One top item per site-day and seed before fallback. Negative top-minus-fixed MSE favors that item. |
| Figs. 4, S1, S2 | `sensitivity.py` | `analysis/sensitivity.csv`. Nested K = 4, 8, 16, then forced adoption, P10, P20, P30 and fixed fusion with K = 8. All five data plots go to `figures/`. |
| Note 2 | `python cost.py` | Parameter counts, number of offline outputs and single-thread timing of the ranker on prepared features. Timing depends on hardware. |

## How to interpret the runs

Each region has its own model. Australia uses seeds 11, 22, 33, 44 and 55. China and Romania use 11, 22 and 33. A trains the forecaster. Both parts of B train the ranking and fallback models. C selects a common percentile for a given configuration with seed-specific cutoffs. D covers 904 site-days. D results were inspected while revising the decision rule and comparing baseline configurations. The reported comparisons are retrospective.

Setting R is used in the main tables. S tests a lower tree learning rate and smaller or shorter neural fits. XGBoost uses 20 trees of depth 2 in both. The settings were compared manually. Raw hourly outputs enter the metrics. The no-knowledge action suppresses both additional inputs to a predictor trained with mixed inputs. It does not train a separate predictor. The oracle uses observed outcomes only in the offline analysis.
