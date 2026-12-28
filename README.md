# AttnAlloyGen | Reproducible inference example

Companion to *Ultra corrosion-resistant magnesium alloys by interpretable generative artificial intelligence*.

This standalone v1.0.2 package checks the archived 2025 temporal split predictions and demonstrates generation and scoring of magnesium alloy compositions. It includes the demo and attention checkpoints, data, preprocessing, and training scripts. See [the source snapshot](https://github.com/Lottatto/AttnAlloyGen/tree/c364c93b62a124e437f759833dfa511d01b7752e/AttnAlloyGen) for the wider research workflow, including search, ablations, extraction, active learning and interpretation. This example covers a subset of the study.

## Install

Use Python 3.12. Clone the repository or download and extract the source archive. Open a terminal in the folder containing this README. Enter the code directory once before installing dependencies.

```bash
cd AttnAlloyGen-v1.0.2
```

Run all remaining commands from this directory, which contains `run_demo.py` and `requirements-analysis.txt`. All paths in the file guide are relative to it. If you open a new terminal, return to this directory and reactivate the environment.

Create an isolated environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-analysis.txt
```

On Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`. The tested system was Linux, Python 3.12 and PyTorch 2.6.0+cpu. The requirements pin direct dependencies. Allow several minutes for downloads. Once installed, the demo needs no network, LLM credentials or GPU.

## Run the offline demo

```bash
python run_demo.py
python verify_demo.py
```

The first command runs five programs in sequence on CPU. The results folder is created automatically. Files of the same name are overwritten. Start from a fresh extraction. No retraining, API credentials or network requests are required after installation. Some scripts print progress messages in Chinese.

| Program                      | Output in results/                        | Purpose                                                                                                                                                          |
| ---------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| demo.py                      | comparison.csv and candidates.xlsx        | Verify 29 archived predictions within 0.00001 mm/yr and generate ten candidates.                                                                                 |
| analysis/acquire.py          | acquisition.xlsx                          | Score those candidates using 30 MC dropout passes. Compare ascending raw mean, ascending mean minus one standard deviation, and descending expected improvement. |
| analysis/replay_weights.py   | checkpoint_scores.csv and temporal_mc.csv | Evaluate the baseline and four updated models on the same 29 later-year records (145 predictions).                                                               |
| analysis/shap_combinednet.py | shap/                                     | Explain 13 physical descriptors (Fig. 3a).                                                                                                                       |
| analysis/attention_viz.py    | seed_8192/attention_maps/                 | Export mean and per-head Transformer attention maps (Fig. 3e).                                                                                                   |

The second command checks the default ten candidates, five checkpoint scores, 13 SHAP feature importances and 80 mean attention values using bundled references and consistency checks. It needs no separate workbook. Successful checks print PASS. Run it before changing the example inputs.

For generation alone install requirements.txt and run `python demo.py`. Use `python demo.py --verify-only` for the baseline check. The demo accepts `--n 20` for a different candidate count. The ranking script reads results/candidates.xlsx. Element columns contain atomic fractions and columns ending in _wt% contain mass percentages. The workbook retains raw and zero-floored predictions.

## Scope and reproducibility

The four iteration workbooks restore the cumulative preprocessing for the saved weights. No experimental batch is rescored. The generated pool is illustrative. This release does not reproduce the historical pool in Supplementary Fig. 24, Supplementary Table 5, or the five-trial comparison in Fig. 2g.

### Checks against the paper

Using the supplied weights on CPU, the baseline reproduced 29 archived predictions (R² 0.809243, RMSE 1.492082 mm/yr, MAE 1.027086 mm/yr). All 145 deterministic predictions across five checkpoints agreed with Supplementary Fig. 23 within 0.00001 mm/yr. The maximum absolute differences for Fig. 3a and Fig. 3e were 4.97e-6 for 1,300 SHAP values and 4.99e-7 for 80 mean attention values.

MC dropout depends on random masks. For Supplementary Fig. 23, 129 of 145 reported standard deviations fell within the empirical central 95% ranges across 50 seeds. The mean absolute difference at seed 42 was about 0.192 mm/yr. The source uncertainties were not reproduced exactly.

Rescoring experimental records gave different predictions from Supplementary Table 5. The original candidate input vectors have not been verified. The demo does not rescore those batches.

## Method and limits

- The predictor uses data/database_colab_text_new1.xlsx. After preprocessing, 134 rows from 42 papers before 2025 supply the fitted numerical scales. Category IDs use the full table to match the checkpoint. The remaining 29 rows come from eight papers dated 2025 or later.
- The example reconstructs the CombinedNet input order, loads weights/model_cutoff2025.pth and compares with data/predictions.csv. No fitting of network weights occurs in the demo.
- With seed 42 the generator loads weights/WAE_model_weights_pw.pth, samples the latent space and applies the original composition constraints. src/features.py computes descriptors and assigns six categorical fields using the closest pre-2025 composition by weighted Euclidean distance. These are assumed processing and testing conditions.
- The workbook contains model outputs only. A zero after clipping does not establish zero corrosion. Inspect the raw value and flag before interpreting ranks. No physical experiment or full active-learning cycle is performed.
- **Evaluation scope.** The historical hyperparameter search and early stopping used the later-year labels. Checkpoint agreement tests computational reproducibility only. The resulting metrics cannot be interpreted as an untouched test-set estimate.

## Optional training

These commands are for experimentation. Previous CPU retraining with seed 119700 yielded CombinedNet R² 0.728273, below the archived 0.809243. WAE retraining also gave different weights. The original training trajectory has not been reproduced.

Run from the code directory. For a CPU comparison use a CPU build of PyTorch and set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before starting Python.

```bash
python src/year_split_replay.py --cutoff 2025
python src/train_wae.py --data data/database_colab_text_pw.xlsx --out results/pw/retrained.pth
```

The first command replays the fixed hyperparameters, including historical early stopping, and writes results/year_split_results_2025/. The WAE command uses the pw workbook for 2,300 epochs and saves a new checkpoint and plots. Arial font warnings affect plot typography. The demo always uses the supplied weights.

The MIT license covers the code. Please cite the associated paper and identify the source revision when reporting comparisons.

## Analysis workflows

Run commands from the code directory. Each command writes under results/ and replaces earlier outputs with the same names. Use only trusted checkpoint and pickle files. The supplied preprocessor objects are from Model/year_split_results_2025 at the linked revision. No training is necessary for the figure checks.

### Figure 3a and 3e

```bash
python -m pip install -r requirements-analysis.txt
python analysis/shap_combinednet.py
python analysis/attention_viz.py
```

SHAP uses the archived CombinedNet, 100 background and 100 explained training rows and 200 Kernel SHAP samples. It varies the 13 descriptors with composition at the training mean and categories at their modes. Outputs include results/shap/shap_combinednet.svg and per-sample CSV files.

The attention script uses the separate Transformer in weights/attention_8192.pth (original Weights/best_model.pth), not CombinedNet. It averages four final-layer heads over 31 records. Outputs are under results/seed_8192/attention_maps/. Offline execution uses cached MiniLM input embeddings, checked against the ordered text fields. To recompute them, install requirements-encoder.txt and run python analysis/attention_viz.py --encode. This downloads sentence-transformers/all-MiniLM-L6-v2 unless MINILM_PATH points to a local copy. The regenerated cache is written to the output folder.

With the separate paper workbook, optionally run the following after generating both analyses. This command also compares the round scores if present.

```bash
python analysis/check_figures.py "path/to/Source data.xlsx"
```

### Active learning — archived weights (recommended)

Run from the code directory. No training is needed.

```bash
python analysis/replay_weights.py
```

The predicted column is computed in evaluation mode. For estimated uncertainty on the 29 later-year records, each checkpoint uses 30 stochastic passes per seed and 50 seeds (42–91). The reported sigma uses the population standard deviation of the raw predictions at seed 42. The percentiles describe variation in sigma across seeds, not prediction limits. The original dropout masks are unknown. Run `python analysis/replay_weights.py --repeats 5` for a shorter check.

Optional comparison with the separate paper workbook after running the demo:

```bash
python analysis/compare_mc.py "path/to/Source data.xlsx"
```

This checks Supplementary Fig. 23 model labels, years, experimental rates and row order before comparing predictions and sigma separately. To explore retraining with four cumulative updates, run `python analysis/al_year_split.py` separately.

### Literature extraction

```bash
python extraction/extract_new_kimi.py extraction/example.csv
```

Offline by default. The synthetic example has three rows across two papers. Inspect the two JSON prompt previews in results/extraction/. Use CSV or XLSX with the four headers in the example. The original stage-2 prompt retains references to the original worksheet letters. Use the header names to map inputs. Optional condition fields are listed in FIELDS.

Live mode requires the openai package, an externally set MOONSHOT_API_KEY and authorized PDFs named by DOI with slashes replaced by underscores. Run python extraction/extract_new_kimi.py anchors.xlsx --live --pdf-dir papers only if authorized to upload the PDFs and submitted data to Moonshot. Charges may apply. The script requests the historical moonshot-v1-32k at temperature 0.3. Model availability is not guaranteed. Review the returned text manually. This script fills missing fields from known anchors and does not perform the five-model benchmark.

## File guide

- run_demo.py runs the offline pipeline. verify_demo.py checks the default outputs. analysis/check_figures.py and analysis/compare_mc.py accept the separately distributed paper Source Data workbook.
- demo.py runs verification, generation and prediction. src/generator.py samples latent compositions. src/features.py computes descriptors and assigns conditions.
- src/year_split_replay.py defines CombinedNet and its optional training loop. src/train_wae.py trains the generator.
- data/database_colab_text_new1.xlsx supplies CombinedNet and active learning. data/database_colab_text_pw.xlsx supplies the Transformer and optional WAE training.
- data/predictions.csv contains the archived benchmark. data/iterations/ contains the four cumulative update inputs. examples/ contains the three reference tables required by verify_demo.py.
