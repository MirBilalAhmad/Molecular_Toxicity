# Data

| Folder | What it is | Tracked |
|---|---|---|
| `raw/`, `Clintox/` | Tox21 Challenge per-assay files and ClinTox, exactly as distributed | yes |
| `clean/` | Curated data after standardization, InChIKey deduplication and label-conflict removal. One row per compound: `std_smiles` plus the label column(s). These are what every result in the paper is computed from. | yes |
| `splits/` | The exact Bemis–Murcko scaffold split indices used in the paper: `<endpoint>_seed<N>.npz` with `train`/`valid`/`test` index arrays, plus `manifest.json` recording partition sizes, which splits were rejected as degenerate, and the number of scaffolds shared between train and test (zero for every split). | yes |
| `external/` | ToxCast download for the external validation that is noted as future work | yes |
| `features/` | 5,504-dimensional feature matrices, ~41 MB. **Not tracked** — regenerate with `python build_features.py --all` (a few minutes). | no |

## Reproducing the curated data

`python build_clean_datasets.py --all` regenerates `clean/` from `raw/` and `Clintox/`.
The curation is deterministic, so the output should match byte for byte.
