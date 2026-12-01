# Splits

One CSV file per experimental condition:

| File | Condition | Splits |
|---|---|---|
| `main.csv` | in-distribution | train, val, id |
| `cross_event.csv` | unseen event (California wildfires held out) | train, val, id, wildfire |
| `cross_generator.csv` | unseen generators (train on SD v1.5) | train, val, id, sd14, sdxl |

Columns:

- `split`: train, val, or the name of the test set
- `label`: 0 = real photograph, 1 = AI-generated
- `file`: for real images, the path inside CrisisMMD v2.0 (`data_image/<event>/<date>/<tweet_id>_<n>.jpg`); for synthetic images, the file name

Splits are grouped by real photo (seed 42): all posts that share a photo, together with their synthetic counterparts, are in the same split. No tweet text is included; captions come with CrisisMMD.

The files are written by `tools/manifest_to_csv.py` from `final_fm/split_manifest.json`.
