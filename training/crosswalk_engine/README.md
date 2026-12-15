# Train the Crosswalk road matcher

This directory contains labels and training code for the [road matching engine](../../packages/crosswalk_engine/README.md).
Training runs independently of Spark and the Crosswalk lab.
Training uses Python 3.14 and its own lockfile. Inference supports Python 3.11.

## Reproduce the model

From `training/crosswalk_engine`, run the following check. It verifies the
split counts and input keys, fits the full model in a temporary directory
and compares its booster bytes and calibration knots to the packaged model.

```sh
uv run --locked python check.py
```

The [Test Crosswalk training workflow](../../.github/workflows/test_crosswalk_training.yml)
runs the archive client tests offline on changes to training or the bundled
model. Run it manually to include the full reproduction check.

The first fit downloads **5.82 MiB** of feature tables from Crosswalk's
public R2 archive. The check above and feature refresh also fetch the paired
lines, bringing the total to **16.18 MiB**. Each run verifies the SHA-256
hashes in [tables.json](tables.json). The verified files under
`tables/2adb6e1650cc/` work offline. Inference needs no training files.

To use a mirror, set `CROSSWALK_TRAINING_BASE` to the HTTPS directory
containing the four files. To prefill an offline checkout, copy that cache
directory from a verified run. A hash mismatch stops the run. Move the
affected file out of the cache to download it again.

## Fit and evaluate a candidate

Each command writes a new directory with `spark_model.json` and
`spark_manifest.json`. The engine can load them with `MatchModel.load`.
The output manifest describes this run, so its version digest differs
from the packaged model even when the booster and calibration match.

```sh
uv run --locked python train.py /tmp/road-dev
uv run --locked python train.py /tmp/road-eval --evaluate
uv run --locked python train.py /tmp/road-full --full
```

The default fit uses development rows. Every training fold gives the automatic
rows the same total weight as the human rows, evenly divided between drift and
source-linked pairs. Isotonic calibration uses only human predictions from
five grouped folds. The group columns keep related segments or OSM ways
together. The feature order and hyperparameters come from the engine manifest.

`--evaluate` scores the 881 eligible human test pairs at raw score ≥ 0.5.
The reference development fit yields 432 true matches, 33 wrong and 32 missed.
The holdout covers tiles in familiar cities. It measures pair classification
before link selection. The [model card](../../packages/crosswalk_engine/docs/model-card.md)
describes regional coverage and limitations. `--full` includes test rows
and has no independent evaluation of its own.

## Inputs

| Files | Contents |
|---|---|
| `labels/human/` | 5,110 original verdicts across 34 datasets. The join on dataset, GERS ID and target ID selects 4,689 eligible pairs from 33 datasets. Unsure and other ineligible pairs stay outside the fit. |
| `human.parquet`, `auto.parquet` | The 38 model features and frozen groups and splits for the eligible human pairs and 43,779 automatic OSM pairs. The trainer takes human verdicts from the CSVs. |
| `human_inputs.parquet`, `auto_inputs.parquet` | Projected WKB and attributes for feature experiments, keyed in the same order. Each row carries its UTM EPSG code. Snapshot IDs preserve the mapping from labelling-time IDs. |
| `labels/stitching/` | Optional link review data for 397 groups in 22 datasets. These records are separate from training and require the corresponding networks to review in context. |
| [S2.json](S2.json) | File hashes, releases and projection information for the 34 public city datasets. |

The `split` column separates 3,760 human and 43,776 automatic development
pairs from the 881 test pairs. Another 48 human pairs excluded from scoring
after audit and three automatic pairs in test tiles are `refit_only`.
`dev_group` describes the development population and `group` the full fit.
The split assignments apply to this snapshot. New examples need their own
split and grouping decisions.

## Label semantics

One person supplied all 5,110 verdicts in `labels/human/`. A pair verdict
asks whether the lines represent the same physical way and network role
along their overlap. A match can still lose to another link in the picker.
For ambiguous junctions and divided roads, see the [labeling rules](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/docs/MATCHING_MERGING_RULES.md#labeling-contract)
and [changes in the rubric by date](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/docs/LABELLING.md#which-rules-a-pair-label-was-made-under).

`labels/stitching/` evaluates final links separately. The `label_semantics`
column determines how to read the 397 groups.

| Value | Groups | What the reviewer confirmed |
|---|---:|---|
| `pair` | 326 | The exact links in `selected_edges`. An empty list rejects every candidate. |
| `set` | 71 | Only the membership in `ref_ids` and `target_ids`. Leave these groups out of edge metrics. |

Of the 326 edge decisions, 288 come from an LLM panel (`labeler` starts
with `panel_`) and 38 from a human. All 71 membership decisions are human.
Neither kind supplies pair classifier training labels.

## Update the parity examples

From `packages/crosswalk_engine`, regenerate the affected synthetic examples
after an intentional change. The first script covers scoring, features and
version fields. The second covers link selection with fixed input scores.
Review the changed cases before accepting the new expectations.

```sh
uv run --locked python scripts/build_engine_examples.py
uv run --locked python scripts/build_engine_link_examples.py
uv run --locked python scripts/check_parity.py examples
```

## Recompute features

Use the inference package's environment for pair computations, then return
to the training environment for fitting. The refresh writes separate tables
and reports differences against the reference inputs with NumPy's
`isclose(equal_nan=True)` defaults.

```sh
uv run --locked --project ../../packages/crosswalk_engine python refresh.py /tmp/road-tables
uv run --locked python train.py /tmp/road-candidate --tables /tmp/road-tables
```

The OSM inputs record which physical values to hide. The 1,264 older drift
pairs lack the original names and baseline physical rules. The refresh
preserves their cached name and physical features and refuses to carry them
across feature versions. Rebuilding those inputs requires the
[drift sources](https://github.com/brad-richardson/crosswalk/tree/3c33f0747521dd337dff75a28a2555e87891733b/research/osm_drift_examples_2026-12)
and [physical evidence](https://github.com/brad-richardson/crosswalk/tree/3c33f0747521dd337dff75a28a2555e87891733b/research/physical_osm_2026-12).
Network-level features are outside the scoring model. The picker reads the
network lines, directions and junctions at run time.

## Optional full networks

`uv run --locked python snapshot.py /tmp/road-networks` checks local S2 files
and downloads missing ones from the public archive. The 192 objects total
3.11 GiB. For another mirror, pass `--base` with the HTTPS directory containing
the files. Inference, feature refresh and refitting do not use this download.

## Data credits

The [source inventory](sources.json) lists individual datasets, attribution,
terms and source URLs. The [MIT license](LICENSE) covers code. The data retain their
source terms. Contains data from the [Overture Maps Foundation](https://overturemaps.org/).
Overture transportation and the automatic examples use data © [OpenStreetMap
contributors](https://www.openstreetmap.org/copyright), available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
The [reference revision](https://github.com/brad-richardson/crosswalk/tree/3c33f0747521dd337dff75a28a2555e87891733b)
contains the full evaluation and source preparation records.
