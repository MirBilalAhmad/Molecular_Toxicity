# Molecular_Toxicity
Machine learning pipeline for molecular toxicity prediction
## Install

```bash
git clone https://github.com/<user>/drug-toxicity-protocol-audit.git
cd drug-toxicity-protocol-audit
pip install -r requirements.txt
```

RDKit is the only awkward dependency; `pip install rdkit` works on current Python. `torch` is
needed only for the multitask baseline.

## Reproducing the paper

Feature matrices are not tracked (~41 MB), so build them first:

```bash
python build_features.py --all          # writes data/features/*.npz
```

Then, in order of the paper:

| Step | Command | Produces |
|---|---|---|
| Curation | `python build_clean_datasets.py --all` | `data/clean/`, `results/standardization_report.csv` |
| Split indices | `python export_splits.py --seeds 3` | `data/splits/` |
| Protocol audit (Table 1) | `python run_leakage_audit.py --all` | `results/leakage_audit.json` |
| ClinTox audit | `python run_clintox_audit.py` | `results/clintox_audit.json` |
| Models + ensemble (Table 2) | `python run_ensemble_optuna.py --all --seeds 3 --trials 20` | `results/final_raw.csv` |
| Representation ablation (Table 3) | `python run_step6_features.py` | `results/nr-ahr_feature_sets_summary.csv` |
| Conformal prediction | `python run_step2b_conditional_validity.py` | `results/nr-ahr_conditional_validity.csv` |
| Toxicophore enrichment (Table 4) | `python run_step3_toxicophore_matrix.py` | `results/toxicophore_matrix_long.csv` |
| Tanimoto-kernel SVM | `python run_step4_svm.py` | `results/nr-ahr_svm_vs_gbm_summary.csv` |
| Multitask NN | `python run_step5_multitask.py` | `results/step5_multitask_summary.csv` |

Tables and figures are generated from those result files, never typed by hand:

```bash
python make_tables.py            # paper/table1-4.tex
python make_supplementary.py     # paper/supp/S1-S14.tex
python make_supp_data.py && node build_supp_docx.js   # the Word supplementary
python make_all_figures.py       # all 8 figures, named as manuscript.tex expects
```

The full ensemble run is the expensive step — roughly 90 minutes for all 14 labels × 3 seeds on two
CPU cores. Everything else is minutes.

## What the library does

| Module | Responsibility |
|---|---|
| `src/standardize.py` | Salt stripping, normalization, charge neutralization, InChIKey deduplication, label-conflict handling |
| `src/splits.py` | Bemis–Murcko scaffolds and capacity-balanced scaffold splitting, plus `check_split`, which rejects degenerate partitions |
| `src/featureset.py`, `src/features.py` | The 5,504-feature block; descriptor pruning fitted on training folds only |
| `src/conformal.py` | Mondrian (class-conditional) inductive conformal prediction and the Tanimoto applicability domain |
| `src/alerts.py` | 33 structural alerts as SMARTS, each with positive and negative controls asserted at import |
| `src/decode.py` | Fingerprint bit → atom environment decoding, with consensus fragment and collision counts |
| `src/enrichment.py` | Fisher exact tests, Benjamini–Hochberg FDR, train-discovery / test-confirmation |
| `src/tanimoto.py` | Tanimoto and MinMax kernels, verified against RDKit `BulkTanimotoSimilarity` |

## Two details worth knowing

**Scaffold splitting fails quietly.** A naive splitter that assigns scaffold groups largest-first
and skips any that would overflow a partition can starve the validation set — one very large group
(usually the acyclic compounds, which share an empty scaffold) absorbs the training budget. In our
own earlier analysis this produced validation partitions with zero compounds for some seeds and
conformal error estimates wrong by a factor of four. `src/splits.py` uses capacity-balanced
assignment, and `check_split` rejects any partition that is empty or has fewer than five actives.
Always call it.

**Column sampling ranges matter on sparse fingerprints.** With 5,504 mostly-binary features, the
conventional `max_features` range of 0.1–0.6 is both slow and worse: narrowing it to 0.004–0.05
cut per-trial cost from ~65 minutes to 12–28 seconds *and* improved Random Forest ROC-AUC from
0.860 to 0.910 on NR-AhR.

## Verifying the splits

`data/splits/manifest.json` records, for every endpoint and seed, the partition sizes, whether the
split was rejected, and the number of scaffolds shared between train and test. That count is zero
for all 39 splits. ClinTox is rejected at every seed — with 39 non-approved compounds after
curation it cannot support a scaffold split, which is why the paper recommends against its use as
a benchmark at this size.
