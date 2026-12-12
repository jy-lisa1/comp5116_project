# Continual Learning for Evolving Ecological Knowledge

This COMP 5116 project studies catastrophic forgetting in bee-plant interaction
prediction. Given a bee taxon, month, and location, an embedding-based MLP ranks
plant genera. The experiments compare sequential fine-tuning, Elastic Weight
Consolidation (EWC), Learning without Forgetting (LwF), and experience replay.
They also evaluate a proposed evidence-gated method that merges old and new model
weights using per-genus observation counts.

## Setup

Run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
python -m pip install jupyter scikit-learn openpyxl
```

## Prepare the data

Download `globi-bees-filtered_file.tsv.gz` into `data/raw/` from the
[GloBI bee interaction dataset on Zenodo](https://zenodo.org/records/17957582). The batch script also reads the three bee trait CSVs included in `data/raw/`.

```sh
python src/scripts/load_globi_bees.py
python src/scripts/multi_label_batch_transformation.py --output-dir data/processed
```

Preprocessing filters and orients bee-plant records and groups them by bee
species, month, and 0.5-degree grid cell. It writes five multi-label Parquet
batches to `data/processed/` covering 2000–2017, 2018–2021, 2022–2023, 2024,
and 2025. The batches share a vocabulary fitted across the full stream, so
the experiments use a fixed vocabulary known in advance.

## Run the experiments

Start Jupyter with `jupyter notebook` and run the relevant notebook in
[`src/noteboooks/`](src/noteboooks/).

| Experiment | Notebook |
| --- | --- |
| Sequential fine-tuning | [baseline_model.ipynb](src/noteboooks/baseline_model.ipynb) |
| EWC, LwF, and replay | [EWC](src/noteboooks/ewc_model.ipynb), [LwF](src/noteboooks/lwf_model.ipynb), [replay](src/noteboooks/replay_model.ipynb) |
| Method combinations and ablations | [ablation_studies.ipynb](src/noteboooks/ablation_studies.ipynb) |
| Evidence-gated merging | [judge_merge_model.ipynb](src/noteboooks/judge_merge_model.ipynb) |

For the merge experiment, set `JUDGE_MODE` in the notebook to `new`,
`evidence`, or `learned`. The `new` mode is the fine-tuning baseline that
uses the same training split as the merge modes. Shared model code is in
[`src/models/`](src/models/).

## Results

Experiments evaluate held-out data from each batch seen so far. Outputs include
top-five ranking scores such as F1@5, rare-genus recall, and forgetting.
Recorded interactions supply the positive labels, and unrecorded interactions
may still occur in nature.

See [`results/`](results/) and [`runs/ablation/`](runs/ablation/) for saved
outputs. The reported comparisons are preliminary and use seed 42. To regenerate
the comparison plots, run:

```sh
python src/scripts/create_graphs.py
```
