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
    judge.py          # evidence-gated judge (proposed method)
  noteboooks/         # note: folder name has three o's
    baseline_model.ipynb      # naive fine-tuning
    ewc_model.ipynb
    lwf_model.ipynb
    replay_model.ipynb
    ablation_studies.ipynb    # EWC / LwF / replay and their combinations
    judge_model.ipynb         # the proposed method and its ablations
    exploration*.ipynb, add features.ipynb   # data exploration only
results/
  naive_baseline/, ewc_model/, lwf_model/, replay_model/   # per-method CSVs
  judge_ablations/            # one CSV per judge ablation run
  comparison/                 # comparison plots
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

Body size was tested and gave no gain. Also, a value of 0 means "missing", but the model reads it as
"smallest bee". It is therefore off in `judge_model.ipynb`. It is **still on**
(`USE_BODY_SIZE = True`) in `ewc_model.ipynb`, `lwf_model.ipynb`, `replay_model.ipynb` and
`ablation_studies.ipynb`. Keep this in mind when comparing results.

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

Code: `src/models/judge.py`. Experiment: `src/noteboooks/judge_model.ipynb`.

### Idea

Regularisation methods such as EWC and LwF force **one** set of weights to serve both old and new
data, so they always trade one against the other. The judge method doesn't change any weights to
protect old knowledge. Instead it:

- keeps a **frozen old system** that holds everything learned before,
- trains a **new model freely** on the new batch, and
- for **each input and each plant genus**, lets a judge decide how much to trust each of them:

```
p_final = a · p_new + (1 − a) · p_old,        a ∈ (0, 1)
```

`a` close to 1 means "trust the new model" and `a` close to 0 means "keep the old prediction". The
gate can differ by genus: for example, trust the new model on genera that are common in the new
batch, and keep the old prediction on genera the new batch hardly mentions. The main risk the gate
addresses is the new model drifting on such under-represented genera, which is what forgetting looks
like in this task.

Gating and ensembling are known ideas in continual learning. We make no claim of novelty without a
literature search.

### Data split for the judge

Within each batch's 80% training split, `JUDGE_FRACTION = 0.1` of the rows are **held out**, using a
seeded permutation. These held-out rows are never used to train any model, only to train judges. If
models trained on them, the judge would learn to over-trust models on data those models had
memorised.

So each model trains on 72% of a batch (90% of the 80%), 8% is held out for the judge, and 20% is
the test set.

### The 7 signals (`judge_features`)

For each (row, genus) pair, the judge sees:

| # | Signal | Meaning |
|---|---|---|
| 1 | `p_old` | old system's probability |
| 2 | `p_new` | new model's probability |
| 3 | `abs_diff` = \|p_new − p_old\| | how much they disagree |
| 4 | `log_label_before` | log(1 + positives of this genus in earlier batches) |
| 5 | `log_species_before` | log(1 + rows of this bee species in earlier batches) |
| 6 | `log_label_now` | log(1 + positives of this genus in the current batch) |
| 7 | `log_species_now` | log(1 + rows of this bee species in the current batch) |

All counts come from **model-training rows only**: earlier batches for `*_before` and the current
batch for `*_now`. Species id 0 (unknown) always counts as 0, because unknown rows say nothing about
any one species. The result `z` has shape `(rows, 1053, 7)`.

### Gate modes (`JUDGE_MODE`)

| Mode | How `a` is chosen | Trained? |
|---|---|---|
| `new` | `a = 1`: only the new model is used. This is naive fine-tuning on the same 90% of rows. | no |
| `half` | `a = 0.5`: plain average of old and new | no |
| `evidence` | `a = (n_now + 1) / (n_now + n_before + 2)` per genus, where `n` = genus positive counts | no |
| `learned` | `a = Judge(z)` | yes |

**The `evidence` rule** sets the trust to the share of all evidence about a genus that comes from the
new batch. The +1 and +2 are Laplace smoothing. Examples:

| n_before | n_now | a | Effect |
|---|---|---|---|
| 90 | 10 | 0.11 | Mostly keep the old prediction |
| 50 | 50 | 0.50 | Plain average |
| 0 | 40 | 0.98 | Trust the new model |

**The `learned` judge** (`Judge` class):

- `JUDGE_HIDDEN = 0` (the main method) is a **logistic regression**: `a = sigmoid(w · z + b)`, with 8
  parameters. Its weights are easy to read: a positive weight on a signal means "trust the new model
  more when this signal is high".
- `JUDGE_HIDDEN = 32` (ablation) is a small MLP: `Linear(7→32) → ReLU → Linear(32→1) → sigmoid`,
  which can learn non-linear rules.
- The features are standardised with a mean and standard deviation computed on the practice rows and
  stored inside the judge.

### Per-batch procedure

For batch *t*:

1. **Train the new model.** Make a deep copy of the previous batch's model, or a fresh model for
   batch 1. Train it on batch *t*'s model-training rows for 8 epochs, with the shared BCE loss and a
   **fresh** AdamW optimizer, and no CL penalty. Then freeze a copy.
2. **Pick practice rows** (from batch 2 on). Take an **equal number from every batch seen so far**:
   the stored held-out rows of batches 1…*t*−1, plus a random sample of batch *t*'s held-out rows.
   Balancing matches the `avg_seen_*` metrics, which weight every batch equally.
3. **Train the judge** (`learned` mode only).
   - `p_old` comes from the current gated system and `p_new` from the new model. Both stay frozen,
     and only the judge is fitted.
   - Loss: BCE on `p_final` against the true labels, with the same `pos_weight` as the models.
   - Optimisation: full batch, Adam, `JUDGE_STEPS = 300`, `JUDGE_LR = 0.05`.
4. **Add the stage.** The frozen new model, its judge (or rule) and its evidence counts are appended
   to the `GatedSystem`.
5. **Update the judge memory and counts.**
   - Batch *t*'s held-out rows are added to memory.
   - Every stored batch is then trimmed to `JUDGE_MEMORY // (number of stored batches)` rows, so the
     memory is capped at **1,024 rows in total**, the same budget as replay. Per batch that is 1,024,
     512, 341, 256 and then 204 rows.
   - The `*_now` counts are added to the `*_before` counts.
6. **Evaluate** the gated system on the test set of every batch seen so far, using the shared
   `evaluate_on_batch`.

### How prediction works (`GatedSystem`)

The stages form a chain, and the "old system" at stage *t* is itself the gated mix of stages 1…*t*−1:

```
p = sigmoid(model_1(x))
for stage in 2..t:
    p_new = sigmoid(model_stage(x))
    a     = gate_stage(p, p_new, x)        # judge or rule
    p     = a · p_new + (1 − a) · p
return logit(p)
```

Returning logits rather than probabilities lets `evaluate_on_batch` score the gated system like any
single model. Rows are processed in chunks of 4,096 to limit memory use.

### Invariants (do not break)

- Judge practice rows are never used to train any model.
- Practice rows are balanced across seen batches.
- Evidence counts for stage *t* use training rows only: batches before *t* for `*_before`, and batch
  *t* for `*_now`.
- Stored old rows are capped at `JUDGE_MEMORY` in total.
- Rarity for evaluation is defined from earlier batches only.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `JUDGE_FRACTION` | 0.1 | share of each batch's training rows held out for the judge |
| `JUDGE_MEMORY` | 1024 | maximum stored old held-out rows, split equally across earlier batches |
| `JUDGE_MODE` | `"learned"` | `"learned"`, `"half"`, `"evidence"` or `"new"` |
| `JUDGE_HIDDEN` | 0 | 0 = logistic regression, 32 = MLP |
| `JUDGE_STEPS`, `JUDGE_LR` | 300, 0.05 | judge optimisation |

Implementation details:

- Body size is off; there are 5 continuous features.
- `pos_weight` is computed from batch 1's model-training rows (90%).
- Before each batch, the model chain is reseeded with `RANDOM_SEED · 1000 + batch_id`. Every
  ablation therefore trains **exactly the same models**, and runs differ only in the gate.

### Running the ablations

Each run changes one setting:

| Run | `JUDGE_MODE` | `JUDGE_HIDDEN` | Purpose |
|---|---|---|---|
| 1 | `new` | 0 | naive fine-tuning on the same 90% of training rows: **the fair baseline** |
| 2 | `half` | 0 | plain average; the judge must beat this |
| 3 | `evidence` | 0 | hand-written rule |
| 4 | `learned` | 0 | the method |
| 5 | `learned` | 32 | MLP ablation |

`JUDGE_MODE`, `JUDGE_HIDDEN` and `RANDOM_SEED` can be set as environment variables before starting
Jupyter or Python, for example `JUDGE_MODE=evidence`. Otherwise, change the defaults in the
notebook's first cell.

Each run writes one CSV to `results/judge_ablations/judge_<mode>_h<hidden>_seed<seed>.csv`. It never
overwrites: if the name is taken, it adds `_2`, `_3` and so on. The file is in long format, with
columns `table, metric, after_batch, eval_batch, value`, and holds the same metrics the baseline
saves: the summary columns, the macro-F1, accuracy and macro/micro-precision matrices, and the
per-batch forgetting table. To get a matrix back:

```python
df = pd.read_csv("results/judge_ablations/judge_evidence_h0_seed42.csv")
df[df.metric == "macro_f1"].pivot(index="after_batch", columns="eval_batch", values="value")
```

The ranking metrics (Hit@5 and the others), memory use and the learned judge's weights are printed by
the notebook but not saved.

Compare the judge with **run 1**, not with `baseline_model.ipynb`. The baseline trains on 100% of
the training rows, so it isn't a like-for-like comparison.

### Cost

Prediction runs every stage's model, so cost grows with each batch: after batch 5 the system holds 5
models, about 2.4M parameters. Planned fixes, in order of preference:

1. Run the judge only on each input's candidate genera (the union of both models' top 50); the rest
   keep `p_old`. Sub-sample negatives when training the judge.
2. Merge the old and new weights into one model: one blend factor λ for the body, and a per-genus
   `a_g` (from counts) for the output-layer rows. First check that merging is smooth for
   λ ∈ {0, 0.25, 0.5, 0.75, 1}.
3. Distil the chain into a single model after each batch.

---

## Results so far

**All results are from a single seed (42).** Differences of 0.01–0.02 in Hit@5 are not confirmed.
At least 3 seeds are needed before any claim.

Scores after batch 5, averaged over all five test sets (`avg_seen_*`):

| Method | Hit@5 | Recall@5 | nDCG@5 | Rare Recall@5 | Hit@5 forgetting | Memory |
|---|---|---|---|---|---|---|
| Judge: `evidence` rule | **0.425** | **0.319** | **0.253** | 0.041 | **0.003** | 5 models |
| Judge: `half` | 0.419 | 0.315 | 0.251 | 0.032 | 0.039 | 5 models |
| Judge: `learned`, MLP | 0.409 | 0.307 | 0.242 | 0.020 | 0.059 | 5 models + 1,024 rows |
| Replay (rarity-aware)\* | 0.404 | 0.303 | 0.242 | **0.095** | 0.068 | 1 model + 1,024 rows |
| LwF\* | 0.404 | 0.304 | 0.239 | 0.047 | 0.056 | 2 models |
| Judge: `learned`, logistic | 0.388 | 0.291 | 0.230 | 0.034 | 0.092 | 5 models + 1,024 rows |
| Judge: `new` (fair baseline) | 0.386 | 0.289 | 0.229 | 0.035 | 0.093 | 1 model |
| EWC\* | 0.375 | 0.276 | 0.216 | 0.057 | 0.057 | 1 model + Fisher |

\* EWC, LwF and replay ran with body size on, on 100% of the training rows, and with one optimizer
kept across batches. The judge runs use 90% of the training rows with body size off. These rows are
therefore not a controlled comparison.

What the results suggest so far:

- **Keeping the old models helps.** Both fixed gates (`half` and `evidence`) beat naive fine-tuning
  by more than 0.03 Hit@5, and they lead the table.
- **The learned logistic judge doesn't help yet.** It ends up close to `new`. Its weights favour
  whichever model gives the higher probability, which mostly means the new one. One likely cause,
  not yet tested, is the training loss: BCE with `pos_weight` rewards raising probabilities rather
  than ranking the top 5 correctly.
- **The `evidence` rule nearly removes forgetting, but scores lowest on the newest batch** (Hit@5
  0.411 vs about 0.48). It holds back the new model wherever older batches have more evidence.
- **Replay is clearly best for rare genera.**

---

## Known issues and open work

- **Seeds.** All results come from one seed. Run at least 3 before claiming a difference.
- **Body size.** It is still on in the EWC, LwF, replay and ablation notebooks; a fair comparison
  needs it off everywhere.
- **Baseline notebook.** `baseline_model.ipynb` uses 4 continuous features and threshold-only
  metrics.
- **Judge training.** Try a ranking-aware loss, or no `pos_weight`, for the learned judge.
- **Missing runs.** There is no uniform-replay standalone run (`RARITY_AWARE = False`, body size
  off), no joint-training upper bound, and no popularity baseline.
- **Possible leakage.** The random row split can put near-duplicate rows in both train and test.
- **Label and vocabulary quality.** The species vocabulary includes non-species entries (BOLD codes,
  single-word and higher-rank names), and some plant labels are not genera.
- **Preprocessing defaults.** `multi_label_batch_transformation.py` defaults `output_dir` to
  `data/processed/audited` when called as a function. Run as a script, it writes to
  `data/processed`.
