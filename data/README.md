# Dataset

Place the assignment-supplied workbook here as `spotify_listener_dataset.xlsx`.

| Worksheet | Rows | Columns | Purpose |
|---|---:|---:|---|
| `user_data` | 3,200 | 18 | Listener characteristics, behaviour, experiment group and outcomes |
| `daily_trends` | 120 | 4 | Daily activity, January 1–April 30, 2026 |
| `data_dictionary` | 22 | 3 | Column definitions |

The workbook was provided for an educational case study. Its redistribution rights have not been established. The raw workbook is intentionally excluded from Git; obtain it from the authorized dataset provider. The MIT license at the repository root applies only to the author's original code and documentation, not the dataset or third-party materials. Review permission for publishing derived outputs as well.

## Synthetic public demo

Run `python scripts/make_demo_data.py --seed 42` from the repository root to
create `data/spotify_listener_dataset_demo.xlsx`. All values are invented by
code; this is not a sample of the restricted workbook or real Spotify data.
The three worksheet names and column schemas match the original, but the default
demo has 1,200 user rows, 120 daily rows and 22 dictionary entries.

Run `python scripts/evaluate_classification.py --demo` for a separately labelled
synthetic report under `outputs/synthetic_demo/classification_holdout/`.
The original workbook and original notebook outputs are preserved.
The generator refuses to overwrite existing workbooks.
