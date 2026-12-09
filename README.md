# Continual Learning for Evolving Ecological Knowledge

**Learning bee–plant interactions over time.** A COMP 5116 project that compares continual learning
(CL) methods on GloBI bee–plant interaction records, and proposes an evidence-gated method.

The dataset is treated as a generic multi-label stream. The contribution is a CL method, not an
ecological finding.

- **Task:** given a bee (species, genus, family), a month and a 0.5° grid cell, rank the plant genera
  the bee visits. This is a multi-label problem with 1,053 plant-genus labels, and only positives are
  recorded.
- **Stream:** 5 chronological batches (tasks): 2000–2017, 2018–2021, 2022–2023, 2024 and 2025.
- **Goal:** learn each new batch without forgetting the earlier ones.

---

## Contents

1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Data preprocessing](#data-preprocessing)
4. [Shared experimental setup](#shared-experimental-setup)
5. [Evaluation](#evaluation)
6. [Methods](#methods): naive fine-tuning, EWC, LwF, replay, combinations
7. [The evidence-gated judge](#the-evidence-gated-judge-proposed-method) (proposed method)
8. [Results so far](#results-so-far)
9. [Known issues and open work](#known-issues-and-open-work)

---

## Repository layout

```
data/
  raw/                          # GloBI export + bee trait tables (download, see below)
  processed/
    bees.parquet                # step 1 output: filtered bee–plant records
    globi_multilabel_batch_{1..5}.parquet   # step 2 output: one file per time batch
    categorical_encodings.json  # id vocabularies (bee species/genus/family, plant genus)
  features.json                 # descriptions of GloBI columns
src/
  scripts/
    load_globi_bees.py                  # step 1: load and filter the raw GloBI export
    multi_label_batch_transformation.py # step 2: build the five batch datasets
    multi_label_transformation.py       # older single-file version (not used by the models)
  models/
    baseline_mlp.py   # BeePlantMultiLabelNN, the network shared by every method
    ewc.py            # EWC (online, Fisher-weighted penalty)
    lwf.py            # LwF: make_teacher, distillation_loss
    replay.py         # ReplayMemory (uniform or rarity-aware)
    judge_merge.py    # evidence-gated weight merging (proposed method)
  noteboooks/         # note: folder name has three o's
    baseline_model.ipynb      # naive fine-tuning
    ewc_model.ipynb
    lwf_model.ipynb
    replay_model.ipynb
    ablation_studies.ipynb    # EWC / LwF / replay and their combinations
    judge_merge_model.ipynb   # the proposed method and its baseline
    exploration*.ipynb, add features.ipynb   # data exploration only
results/
  naive_baseline/, ewc_model/, lwf_model/, replay_model/   # per-method CSVs, incl. f1@5_matrix.csv
  judge_ablations/            # one CSV per judge ablation run
    f1@5_matrices/            # the F1@5 matrix of each judge run (same file name)
  comparison/                 # comparison graphs (F1@5), made by src/scripts/create_graphs.py
    judge_ablations/          # graphs comparing the judge ablations only
runs/ablation/                # ablation_studies.ipynb output (summary.csv, per_batch_metrics.csv)
```

Notebooks find the project root by searching upward for `data/processed/`. They import model code
from `src.` after adding the root to `sys.path`, so they can be run from any folder in the project.

---

## Setup

```bash
pip install -r requirements.txt
pip install scikit-learn openpyxl jupyter   # also needed by the notebooks
```

`requirements.txt` lists only numpy, pandas, pyarrow and torch. The notebooks also import
scikit-learn, for the train/test split and the threshold metrics. Everything runs on CPU: one full
5-batch run of a method takes about 2 minutes.

---

## Data preprocessing

**Source:** GloBI bee interaction export, <https://zenodo.org/records/17957582>.

Put these files in `data/raw/`:

- `globi-bees-filtered_file.tsv.gz`: the GloBI export.
- `bee_trait_20240922.csv`, `Sup Table 4 Morphological Dataset Revised.csv` and
  `Sup Table 5 Trait Data Template.csv`: bee trait tables, used only for body size.

Run both steps from the project root:

```bash
python src/scripts/load_globi_bees.py                  # -> data/processed/bees.parquet
python src/scripts/multi_label_batch_transformation.py # -> data/processed/globi_multilabel_batch_*.parquet
```

### Step 1: load and filter (`load_globi_bees.py`)

1. **Keep a subset of columns:**
   - Taxon names, and the genus, family and order of both the source and the target.
   - The interaction type.
   - `eventDate`, `decimalLatitude` and `decimalLongitude`.
   - Provenance and citation columns.
2. **Parse dates.** `eventDate` is parsed as an ISO-8601 UTC timestamp; dates that can't be parsed
   become missing.
3. **Drop rows with missing values** in `eventDate`, `sourceTaxonName` or `targetTaxonName`.
4. **Keep only bee–plant interactions.** One side must belong to a bee family (Apidae, Andrenidae,
   Colletidae, Halictidae, Megachilidae, Melittidae or Stenotritidae). The other side must belong to
   a recognised plant order: a list of 45 orders, from Rosales and Asterales to Gnetales. The bee can
   be either the source or the target.
5. **Save** to `data/processed/bees.parquet`.

### Step 2: build the five batches (`multi_label_batch_transformation.py`)

1. **Orient every record so the bee is the source and the plant is the target.**
   - A side counts as the bee when its family is a bee family and its order is Hymenoptera or
     missing.
   - Records where the plant is the source and the bee is the target are swapped.
   - Ambiguous records are dropped, for example when both sides look like bees or plants. The script
     prints a count of these as a taxonomy audit.
2. **Extract fields.** `bee_species`, `bee_genus` and `bee_family` come from the source side, and
   `plant_genus` from the target side. Rows missing any of these, the date or the coordinates are
   dropped.
3. **Time.** Parse the date, then extract the year and month. Only records from 2000–2025 are kept.
4. **Space.**
   - Coordinates must be numeric and in range (latitude −90 to 90, longitude −180 to 180).
   - Points are binned to a 0.5° grid: `lat_bin = floor(lat / 0.5) · 0.5`, and the same for
     longitude.
5. **Label vocabulary.** Keep plant genera with at least 20 records over the whole 2000–2025
   dataset, which gives **1,053 genera**. The same label list, in the same order, is used by every
   batch.
6. **Integer ids.**
   - `bee_species_id`, `bee_genus_id` and `bee_family_id` are assigned in sorted order, starting at
     1. Id 0 is reserved for unknown values.
   - Vocabulary sizes: 3,977 species, 303 genera and 7 families.
   - The mappings, including plant genus → column index, are saved to `categorical_encodings.json`.
7. **Body size (optional feature).**
   - Intertegular distance (ITD, in mm) per species is averaged over the three trait tables.
   - Names are matched after reducing them to "Genus species", which removes subgenus, author and
     subspecies.
   - Species with no measurement get `body_size_mm = 0`.
8. **Split by year into batches:**

   | Batch | Years | Rows | Mean genera per row | Body size known |
   |---|---|---|---|---|
   | 1 | 2000–2017 | 28,877 | 2.19 | 67% |
   | 2 | 2018–2021 | 33,631 | 2.15 | 72% |
   | 3 | 2022–2023 | 29,277 | 1.74 | 68% |
   | 4 | 2024 | 29,187 | 1.74 | 69% |
   | 5 | 2025 | 24,180 | 1.82 | 72% |

9. **Group into multi-label rows.** Within each batch, records are grouped by
   **(bee species, month, lat_bin, lon_bin)**. Each group becomes one row, and its target is a
   multi-hot vector over the 1,053 genera: 1 if that genus was recorded for the group. Each row also
   gets `num_target_genera`, the number of positive labels.
10. **Model-ready features:**
    - `month_sin` and `month_cos`: a cyclical month encoding, so December sits next to January.
    - `latitude = lat_bin / 90`.
    - `longitude_sin` and `longitude_cos`: a wrapped longitude, so −180° and 180° coincide.
11. **Save** each batch to `globi_multilabel_batch_{b}.parquet`. The ordered label names are stored
    as JSON in the Parquet schema metadata under the key `multilabel_genus_cols`. Loaders read the
    labels from there rather than guessing them from column names, and check that all five batches
    have identical label columns.

### Model inputs

| Input | Type |
|---|---|
| `bee_species_id`, `bee_genus_id`, `bee_family_id` | categorical, embedded (0 = unknown) |
| `month_sin`, `month_cos`, `latitude`, `longitude_sin`, `longitude_cos` | continuous |
| `body_size_mm` | **dropped**, see below |

Body size worsened the main results. A value of 0 means "missing", but the model reads it as
"smallest bee". It is therefore **not used by any model**: it was removed from the EWC, LwF, replay
and ablation notebooks on 2026-12-08 (EWC, LwF and replay were rerun), and the baseline and merged
notebooks never used it. The column is still written to the batch parquets.

Removing it raised Hit@5 by 0.001–0.005 for EWC, LwF and replay (seed 42), but lowered rare-genus
Recall@5 for replay (0.095 → 0.082) and LwF (0.047 → 0.041); EWC's was unchanged (0.057).

---

## Shared experimental setup

All methods use the same network and training settings, so their results can be compared.

| Setting | Value |
|---|---|
| Train/test split | 80/20 random split per batch, `random_state = 42 + batch_id` |
| Model | `BeePlantMultiLabelNN` |
| Loss | `BCEWithLogitsLoss` with per-genus `pos_weight = neg / pos` from batch 1, clipped to [1, 40] |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Training | 8 epochs per batch, batch size 256 |
| Seed | `RANDOM_SEED = 42` |

**Network (`src/models/baseline_mlp.py`).** The network has three embeddings: species (32
dimensions), genus (16) and family (8), with index 0 as padding. These are concatenated with the
continuous features and passed through
`Linear(→256) → ReLU → Dropout(0.2) → Linear(256→256) → ReLU → Dropout(0.2) → Linear(256→1053)`.
The output is one logit per plant genus, about 484k parameters in total.

**`pos_weight`.** Positives are rare: each row has about 2 positives out of 1,053 labels. Each
genus's positive errors are therefore weighted by its negative-to-positive ratio in batch 1, capped
at 40.

---

## Evaluation

After training on batch *t*, the model is scored on the **test set of every batch seen so far**
(1…*t*). Each metric then forms a matrix where entry `[t, k]` is the score on batch *k* after
training through batch *t*.

**Ranking metrics (the main ones).** The model's top 5 genera per row are compared with the true
genera:

- **Hit@5:** share of rows with at least one true genus in the top 5.
- **Recall@5:** share of a row's true genera that appear in the top 5, averaged over rows.
- **Precision@5:** true genera in the top 5, divided by 5.
- **F1@5** and **nDCG@5:** nDCG also rewards placing true genera higher in the top 5.
- **Rare-genus Recall@5:** recall on genera that are rare in *earlier* training batches, meaning
  1–10 occurrences.

**Threshold metrics** (at a probability of 0.5): accuracy, macro and micro F1, and macro and micro
precision. They are reported for completeness, but they aren't informative here. Almost every label
is 0, so accuracy is about 0.99 for any model.

**Summary columns:**

- `batch_*`: score on the batch just trained.
- `avg_seen_*`: mean score over all batches seen so far. **This is the main comparison number.**
- `avg_forgetting_*`: for each earlier batch, its best earlier score minus its current score,
  averaged over the earlier batches.

`baseline_model.ipynb` still uses an older evaluation function that reports only the threshold
metrics. The other method notebooks share one `evaluate_on_batch`, which includes the ranking
metrics; it should be copied unchanged into any new notebook.

### Graphs (`src/scripts/create_graphs.py`)

Run `python src/scripts/create_graphs.py` after the method notebooks. It overwrites the PNGs in
`results/comparison/`. All graphs use **F1@5**, except the sequential graph, which still uses
macro-F1 and micro-precision.

| File | Content |
|---|---|
| `comparison/f1_matrices.png` | F1@5 matrix heatmap per method |
| `comparison/performance_after_final_batch_comparison.png` | final F1@5 per test batch; forgetting per earlier batch |
| `comparison/sequential_batch_comparison.png` | macro-F1 and micro-precision after each batch |
| `comparison/judge_ablations/judge_ablations_sequential.png` | judge modes: avg F1@5, newest-batch F1@5, avg forgetting after each batch |
| `comparison/judge_ablations/judge_ablations_final.png` | judge modes: final F1@5 per test batch; forgetting per earlier batch |
| `comparison/judge_ablations/judge_ablations_f1_matrices.png` | judge modes: F1@5 heatmaps |

- The method graphs show every folder in `results/` with a `summary.csv`, plus one judge run set by
  `JUDGE_RUN` at the top of the script (currently `judge_merge_learned_seed42`, the proposed method).
- The judge ablation graphs show the runs listed in `JUDGE_ABLATIONS` (`new`, `evidence`, `learned`).
- F1@5 is read from `f1@5_matrix.csv` in each method folder, and from
  `results/judge_ablations/f1@5_matrices/<run>.csv` for judge runs. The EWC, LwF, replay and merged
  notebooks write these files. Forgetting in the F1@5 graphs is computed from the matrix: best
  earlier score minus final score. There is no forgetting for batch 5, the last batch trained.
- The naive baseline's `f1@5_matrix.csv` comes from an older run of `baseline_model.ipynb`.

---

## Methods

All methods train on the five batches in order and are evaluated as described above.

### Naive fine-tuning (`baseline_model.ipynb`)

One model and one optimizer are trained on each batch in turn, with no protection against
forgetting. New updates freely overwrite what was learned from earlier batches, so this is the lower
reference point.

*Note:* this notebook uses 4 continuous features (no `month_sin`) and the older threshold-only
evaluation.

### Elastic Weight Consolidation, EWC (`ewc_model.ipynb`, `src/models/ewc.py`)

EWC protects the weights that mattered for earlier batches.

1. **After each batch** except the last, it estimates how important each weight is. This is a
   **diagonal empirical Fisher**: the squared gradient of the BCE loss, computed row by row on
   `FISHER_SAMPLES = 128` random training rows, then averaged.
2. **Online accumulation.** Importance adds up across batches: `F ← F_new + γ · F_old`, with
   `EWC_GAMMA = 1.0`. The current weights are stored as the anchor `θ*`.
3. **While training on the next batch,** a penalty is added to the loss:

   ```
   loss = BCE + λ · ½ · Σ_i F_i · (θ_i − θ*_i)²        λ = LAMBDA_EWC = 0.01
   ```

   Important weights are pulled back towards their old values, and unimportant ones can move freely.

**Memory:** one Fisher value and one anchor value per weight, about two extra copies of the model.
No data is stored.

### Learning without Forgetting, LwF (`lwf_model.ipynb`, `src/models/lwf.py`)

LwF keeps the new model's predictions close to the old model's, using only the new batch's inputs.

1. **Before each batch** from batch 2 on, a frozen copy of the current model becomes the
   **teacher**.
2. **Distillation loss.** While training on the new batch, the student is also asked to match the
   teacher's softened probabilities. This applies only to genera that appeared in earlier batches:

   ```
   loss = BCE + λ · T² · BCE( student_logits / T , sigmoid(teacher_logits / T) )
   λ = LAMBDA_LWF = 1.0,   T = LWF_TEMPERATURE = 2.0
   ```

   Genera new in this batch aren't distilled, so the model can learn them freely.

**Memory:** one frozen copy of the model. No data is stored.

### Experience replay (`replay_model.ipynb`, `src/models/replay.py`)

Replay keeps a small memory of real training rows from earlier batches and mixes them into training.

1. **Memory budget:** `REPLAY_CAPACITY = 1024` training rows in total.
2. **Mixing.** Each training minibatch of 256 current rows gets `REPLAY_RATIO = 0.25` × 256 = 64
   extra rows, drawn at random (with replacement) from memory.
3. **Updating the memory.** After each batch, the old memory and the new batch's training rows are
   pooled, and 1,024 are kept by weighted random selection:
   - Each row gets a fixed random priority `log(u)`, with `u ~ Uniform(0, 1)`.
   - With `RARITY_AWARE = True`, each row also gets a weight from its rarest positive genus:
     `w = max over the row's genera of clamp(√(10 / (count + 1)), 1, 3)`, where `count` is that
     genus's total in training data so far. Rows with rare genera get weights up to 3.
   - The rows with the highest `log(u) / w` are kept. A larger weight makes a row more likely to
     stay. With `RARITY_AWARE = False`, all weights are 1, which is uniform random retention.

**Memory:** 1,024 stored rows and one model.

### Combinations (`ablation_studies.ipynb`)

This notebook runs 10 variants with the same backbone and settings: the baseline; EWC, LwF and
rarity-aware replay alone; their pairwise and three-way combinations; and random (uniform) replay,
alone and combined with EWC + LwF. When methods are combined, their loss terms are added. LwF
distils only on the current rows, and the BCE term averages over current and replay rows together.

---

## The evidence-gated judge (proposed method)

Code: `src/models/judge_merge.py`. Experiment: `src/noteboooks/judge_merge_model.ipynb`.

### Idea

Regularisation methods such as EWC and LwF force **one** set of weights to serve both old and new
data, using a penalty during training. The judge method instead lets the new model train freely and
decides **afterwards**, per plant genus, how much of the new weights to keep:

- the **old model** holds everything learned before,
- a **new model** (a copy of the old one) is trained freely on the new batch, and
- the two are **merged into one model** using the evidence for each plant genus. Both originals are
  then discarded.

```
output-layer row g (weights + bias):  a_g · new_g + (1 − a_g) · old_g     (one value per plant genus)
every other parameter (the body):     λ · new + (1 − λ) · old              (one shared value)
```

The output layer has one row per plant genus, so `a_g` decides, genus by genus, whether to trust the
new batch (`a_g` near 1) or keep the old knowledge (`a_g` near 0). The body is shared by all genera,
so it gets one blend factor `λ`.

**Cost:** after every batch there is exactly **one model**, the same size as naive fine-tuning, and
prediction is one ordinary forward pass. Fitting the merge adds at most 4 numbers per batch.

Weight averaging (WiSE-FT, model merging in CL such as CoMA/CoFiMA) and class-wise count-weighted
aggregation (federated learning) are known ideas. We make no claim of novelty without a full
literature search.

### Data split for the judge

Within each batch's 80% training split, `JUDGE_FRACTION = 0.1` of the rows are **held out**, using a
seeded permutation. These held-out "practice rows" are never used to train any model, only to fit
the merge. Otherwise the merge would learn to over-trust the new model on data it had memorised.

So each model trains on 72% of a batch (90% of the 80%), 8% is held out for the judge, and 20% is
the test set.

### Modes (`JUDGE_MODE`)

| Mode | Per-genus trust `a_g` | Body `λ` |
|---|---|---|
| `new` | 1 (no merge: keep the new model). Naive fine-tuning on the same 90% of rows; **the fair baseline**. | 1 |
| `evidence` | **Counting rule:** `a_g = (n_now + 1) / (n_now + n_before + 2)` | learned |
| `learned` | `logit(a_g) = c_now · log(1 + n_now) − c_before · log(1 + n_before) + b` | learned |

`n_before` and `n_now` are the positive counts of genus *g* in earlier batches and in the current
batch, from model-training rows only.

**The counting rule** sets the trust to the share of all evidence about a genus that comes from the
new batch. The +1 and +2 are Laplace smoothing. Examples:

| n_before | n_now | a_g | Effect |
|---|---|---|---|
| 90 | 10 | 0.11 | Mostly keep the old weights |
| 50 | 50 | 0.50 | Plain average |
| 0 | 40 | 0.98 | Take the new weights |

Its odds are `(n_now + 1) / (n_before + 1)`, so `logit(a_g) = log(1 + n_now) − log(1 + n_before)`.
The `learned` mode is the same formula with three fitted numbers (`c_now`, `c_before`, `b`). It
starts exactly at the counting rule (`c_now = c_before = 1`, `b = 0`).

### Fitting the merge

- **What is fitted:** `λ` (both merging modes), plus `c_now`, `c_before`, `b` in `learned` mode. At
  most 4 numbers. `λ` starts at 0.5.
- **Loss:** a softmax ranking loss over all genera on the practice rows: the true genera should take
  most of the merged model's probability. This matches the top-5 evaluation.
- **How:** the merged model's prediction is computed directly from the blended weights
  (`torch.func.functional_call`), so the loss can be differentiated with respect to `λ` and the
  trust values. Adam, full batch, `JUDGE_STEPS = 300`, `JUDGE_LR = 0.05`. The old and new models
  stay frozen.
- **Merge check:** before fitting, the notebook prints practice Hit@5 for whole-model blends
  `λ = a = 0, 0.25, 0.5, 0.75, 1`. This confirms that blending the two models is smooth (no collapse
  in the middle). With seed 42 it was smooth at every stage, and the best blends were in between,
  for example at stage 2: 0.386, 0.403, 0.423, 0.423, 0.405.

### Per-batch procedure

For batch *t*:

1. **Train the new model.** Make a deep copy of the current merged model, or a fresh model for
   batch 1. Train it on batch *t*'s model-training rows for 8 epochs, with the shared BCE loss and a
   **fresh** AdamW optimizer, and no CL penalty. Then freeze it.
2. **Pick practice rows** (from batch 2 on). Take an **equal number from every batch seen so far**:
   the stored held-out rows of batches 1…*t*−1, plus a random sample of batch *t*'s held-out rows.
   Balancing matches the `avg_seen_*` metrics, which weight every batch equally.
3. **Merge** (`evidence` and `learned` modes). Fit the merge values on the practice rows and build
   the single merged model. In `new` mode, the new model simply replaces the old one.
4. **Update the judge memory and counts.**
   - Batch *t*'s held-out rows are added to memory, shuffled with **one** permutation for all
     columns so each row keeps its own labels.
   - Every stored batch is then trimmed to `JUDGE_MEMORY // (number of stored batches)` rows, so the
     memory is capped at **1,024 rows in total**, the same budget as replay.
   - The `*_now` counts are added to the `*_before` counts.
5. **Evaluate** the merged model on the test set of every batch seen so far, using the shared
   `evaluate_on_batch`.

### Invariants (do not break)

- Practice rows are never used to train any model.
- Practice rows are balanced across seen batches.
- Evidence counts for stage *t* use training rows only: batches before *t* for `n_before`, and batch
  *t* for `n_now`.
- Stored old rows are capped at `JUDGE_MEMORY` in total.
- Rarity for evaluation is defined from earlier batches only.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `JUDGE_FRACTION` | 0.1 | share of each batch's training rows held out for the judge |
| `JUDGE_MEMORY` | 1024 | maximum stored old held-out rows, split equally across earlier batches |
| `JUDGE_MODE` | `"learned"` | `"new"`, `"evidence"` or `"learned"` |
| `JUDGE_STEPS`, `JUDGE_LR` | 300, 0.05 | merge optimisation |

Implementation details:

- Body size is off; there are 5 continuous features.
- `pos_weight` is computed from batch 1's model-training rows (90%).
- Before each batch, the model is reseeded with `RANDOM_SEED · 1000 + batch_id`.

### Running the experiments

| Run | `JUDGE_MODE` | Purpose |
|---|---|---|
| 0 | `new` | new model only: **the fair baseline** |
| 1 | `evidence` | merge with the counting rule |
| 2 | `learned` | merge with learned trust values |

`JUDGE_MODE` and `RANDOM_SEED` can be set as environment variables before starting Jupyter or
Python, for example `JUDGE_MODE=evidence`. Otherwise, change the defaults in the notebook's first
cell.

Each run writes one CSV to `results/judge_ablations/judge_merge_<mode>_seed<seed>.csv`. It never
overwrites: if the name is taken, it adds `_2`, `_3` and so on. The file is in long format, with
columns `table, metric, after_batch, eval_batch, value`, and holds the same metrics the baseline
saves: the summary columns, the macro-F1, accuracy and macro/micro-precision matrices, and the
per-batch forgetting table. To get a matrix back:

```python
df = pd.read_csv("results/judge_ablations/judge_merge_evidence_seed42.csv")
df[df.metric == "macro_f1"].pivot(index="after_batch", columns="eval_batch", values="value")
```

Each run also writes its F1@5 matrix to `results/judge_ablations/f1@5_matrices/` under the same
file name, for the graphs. The other ranking metrics (Hit@5 and the rest), memory use and the merge
log (merge check, `λ`, trust values) are printed by the notebook but not saved.

Compare with **run 0**, not with `baseline_model.ipynb`. The baseline trains on 100% of the
training rows, so it isn't a like-for-like comparison.

---

## Results so far

**All results are from a single seed (42).** Differences of 0.01–0.02 in Hit@5 are not confirmed.
At least 3 seeds are needed before any claim.

Scores after batch 5, averaged over all five test sets (`avg_seen_*`). "Newest" is Hit@5 on batch 5.

| Method | Hit@5 | F1@5 | Recall@5 | nDCG@5 | Rare Recall@5 | Hit@5 forgetting | Newest | Memory |
|---|---|---|---|---|---|---|---|---|
| Merged: `learned` | **0.418** | **0.137** | **0.313** | **0.249** | 0.026 | 0.031 | 0.449 | 1 model + 1,024 rows |
| Merged: `evidence` (counting rule) | 0.417 | 0.136 | 0.311 | 0.246 | 0.025 | **0.013** | 0.421 | 1 model + 1,024 rows |
| Replay (rarity-aware)\* | 0.409 | 0.134 | 0.307 | 0.246 | **0.082** | 0.060 | **0.486** | 1 model + 1,024 rows |
| LwF\* | 0.408 | 0.133 | 0.307 | 0.242 | 0.041 | 0.054 | 0.481 | 2 models |
| Merged: `new` (fair baseline) | 0.385 | 0.126 | 0.289 | 0.229 | 0.034 | 0.094 | 0.482 | 1 model |
| EWC\* | 0.376 | 0.122 | 0.278 | 0.219 | 0.057 | 0.063 | 0.435 | 1 model + Fisher |

All runs use the same 5 continuous inputs (body size off). \* EWC, LwF and replay train on 100% of
the training rows and keep one optimizer across batches; the merged runs train on 90% (the rest is
held out for the judge) with a fresh optimizer per batch. These rows are therefore not a fully
controlled comparison, and the difference favours EWC, LwF and replay.

The EWC, LwF and replay numbers come from their notebooks as saved on 2026-12-08 (run in Jupyter).
LwF's F1@5 matrix comes from an earlier run than its summary; they differ by at most 0.0008 F1@5.

**Removed earlier versions.** Two earlier versions kept **every** batch's model and mixed their
predictions per input and genus (a chain of gates), so prediction cost grew with each batch (5 models
after batch 5). They were removed on 2026-12-08 because of that cost: v1 (`src/models/judge.py`,
`judge_model.ipynb`) is in git history; v2 (`src/models/judge_v2.py`, `judge_model_v2.ipynb`) was
never committed. Their last results, seed 42, for reference:

| Removed run | Hit@5 | Recall@5 | nDCG@5 | Rare Recall@5 | Hit@5 forgetting | Newest | Memory |
|---|---|---|---|---|---|---|---|
| v2 learned judge, MLP | 0.441 | 0.333 | 0.266 | 0.034 | 0.011 | 0.460 | 5 models + 1,024 rows |
| v2 learned judge, linear | 0.434 | 0.327 | 0.258 | 0.029 | 0.015 | 0.442 | 5 models + 1,024 rows |
| v2 counting rule | 0.425 | 0.320 | 0.253 | 0.044 | 0.003 | 0.414 | 5 models |
| v1 learned, logistic | 0.445 | 0.337 | 0.270 | 0.048 | 0.007 | 0.451 | 5 models + 1,024 rows |
| v1 learned, MLP | 0.433 | 0.327 | 0.260 | 0.049 | 0.014 | 0.445 | 5 models + 1,024 rows |
| v1 `half` (50/50) | 0.419 | 0.315 | 0.251 | 0.032 | 0.039 | 0.467 | 5 models |

These numbers come from runs made after a bug fix: an earlier notebook version shuffled each column
of the stored held-out rows separately, which paired bees with the wrong plants in the practice
rows. The merged model was built after the fix.

What the results suggest so far:

- **Merging helps at no prediction cost.** With one model, the same size as naive fine-tuning, both
  merging modes beat `new` by about 0.03 Hit@5 and cut Hit@5 forgetting from 0.094 to 0.013–0.031.
- **Against EWC, LwF and replay**, the merged runs are about 0.01 Hit@5 ahead of replay and LwF
  (not confirmed with one seed) and 0.04 ahead of EWC. The clearer gain is forgetting: 0.013–0.031
  vs 0.054–0.063.
- **The merge is smooth.** Blending old and new weights doesn't collapse in between; the best
  blends are interior.
- **In the F1@5 graphs**, the merged `learned` run ends best on test batches 1–3 and has the lowest
  forgetting on every earlier batch. It is weaker on the newest batch (0.150 F1@5 on batch 5, vs
  0.163–0.165 for LwF, replay and naive): it remembers more and learns each new batch a little less.
  On the macro-F1 threshold metric it looks weaker; that metric doesn't match how the merge is fitted
  (ranking), so the F1@5 graphs are the relevant ones.
- **Learned trust barely beats the counting rule** (0.418 vs 0.417). It does better on the newest
  batch (0.449 vs 0.421) but forgets more (0.031 vs 0.013).
- **Merging costs about 0.01–0.02 Hit@5** compared with the removed versions that kept all five
  models. Those could also use bee-species counts per input; the merged model can only decide per
  plant genus.
- **Rare genera are the weak point.** The merged runs have the lowest rare-genus recall; replay is
  clearly best there.

---

## Known issues and open work

- **Seeds.** All results come from one seed. Run at least 3 before claiming a difference.
- **Baseline notebook.** `baseline_model.ipynb` uses 4 continuous features (`month_sin` is
  missing) and threshold-only metrics.
- **Ablation notebook.** `ablation_studies.ipynb` was rerun without body size; it writes its results
  to `runs/ablation/` (not `results/`), and they are not used in the graphs or tables above.
- **Training rows.** EWC, LwF and replay train on 100% of the training rows, the merged judge on 90%.
- **Judge comparison.** Run seeds 43 and 44 for the three merged modes before choosing between
  the counting rule and learned trust.
- **Missing runs.** There is no uniform-replay standalone run (`RARITY_AWARE = False`), no
  joint-training upper bound, and no popularity baseline.
- **Possible leakage.** The random row split can put near-duplicate rows in both train and test.
- **Label and vocabulary quality.** The species vocabulary includes non-species entries (BOLD codes,
  single-word and higher-rank names), and some plant labels are not genera.
- **Preprocessing defaults.** `multi_label_batch_transformation.py` defaults `output_dir` to
  `data/processed/audited` when called as a function. Run as a script, it writes to
  `data/processed`.
