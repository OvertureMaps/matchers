# Train the road matching model

This directory contains the training recipe for the [transportation matcher](../../packages/overture_transportation_matcher/README.md).
The labels, the feature tables and the trained model live outside this
repository, and each is pinned here by SHA-256.

| Input | Where it lives | Pinned in |
|---|---|---|
| Pair labels | [OvertureMaps/overture-labels](https://github.com/OvertureMaps/overture-labels/tree/main/labels/transportation/road-matching) | [labels.json](labels.json): commit and file hashes |
| Feature tables and paired lines | Public archive, under `transportation/road-matching/tables/<version>/` | [tables.json](tables.json) |
| Trained model | Public archive, under `transportation/road-matching/models/<version>/` | The package's [pinned_model.json](../../packages/overture_transportation_matcher/overture_transportation_matcher/pinned_model.json) |

Training runs independently of Spark. It uses Python 3.14 and its own
lockfile. Inference supports Python 3.11.

## Reproduce the model

From `training/overture_transportation_matcher`, run the following check. It verifies the
split counts and input keys, fits the full model in a temporary directory
and compares the SHA-256 of both output files to the pinned model.

```sh
uv run --locked python check.py
```

The [Test transportation matcher training workflow](../../.github/workflows/test_transportation_matcher_training.yml)
runs the archive client tests offline on changes to training or the pinned
model. Run it manually to include the full reproduction check.

The first fit downloads **5.79 MiB** of feature tables from the archive and
**1.6 MiB** of labels from GitHub. The check above and feature refresh also
fetch the paired lines, bringing the tables to **15.46 MiB**. Each run verifies
every file's SHA-256. The verified files under `tables/` and `labels/` work
offline. Inference needs no training files.

| To | Do this |
|---|---|
| Read labels from a checkout of overture-labels | Set `OVERTURE_LABELS_DIR` to the checkout. The files are still checked against [labels.json](labels.json). |
| Use a mirror of the tables | Set `TRANSPORTATION_MATCHER_TABLES_BASE` to the HTTPS directory containing the four files. |
| Download a file again after a hash mismatch | Move the affected file out of the cache. A mismatch stops the run. |

## Fit and evaluate a candidate

Each command writes a new directory with `spark_model.json` and
`spark_manifest.json`. The matcher can load them with `MatchModel.load`.
The output holds nothing that varies between runs, so the same recipe
and inputs reproduce both files byte for byte.

```sh
uv run --locked python train.py /tmp/road-dev
uv run --locked python train.py /tmp/road-eval --evaluate
uv run --locked python train.py /tmp/road-full --full
```

The default fit uses development rows. Every training fold gives the automatic
rows the same total weight as the human rows, evenly divided between drift and
source-linked pairs. Isotonic calibration uses only human predictions from
five grouped folds. The group columns keep related segments or OSM ways
together. The feature order and hyperparameters come from [recipe.json](recipe.json).

`--evaluate` scores the 851 eligible human test pairs at raw score ≥ 0.5.
The reference development fit yields 416 true matches, 24 wrong and 34 missed.
The holdout covers tiles in familiar cities. It measures pair classification
before link selection. The [model card](../../packages/overture_transportation_matcher/docs/model-card.md)
describes regional coverage and limitations. `--full` includes test rows
and has no independent evaluation of its own.

## Publish a new model

1. Change the labels in overture-labels, the tables or [recipe.json](recipe.json),
   and update the pins in [labels.json](labels.json) and [tables.json](tables.json).
2. Fit with `--full` and upload the two output files to
   `transportation/road-matching/models/<version>/`. The version is the
   12-digit `MatchModel.version` of the files.
3. Put the version and both files' size and SHA-256 in the package's
   `pinned_model.json`, regenerate the parity examples below and update
   the model card.

## Inputs

| Files | Contents |
|---|---|
| Pair labels | 4,902 original verdicts across 33 datasets. The join on dataset, GERS ID and target ID selects 4,513 eligible pairs from 32 datasets. Unsure and other ineligible pairs stay outside the fit. |
| `human.parquet`, `auto.parquet` | The 38 model features and frozen groups and splits for the eligible human pairs and 43,779 automatic OSM pairs. The trainer takes human verdicts from the label files. |
| `human_inputs.parquet`, `auto_inputs.parquet` | Projected WKB and attributes for feature experiments, keyed in the same order. Each row carries its UTM EPSG code. Snapshot IDs preserve the mapping from labelling-time IDs. |
| [S2.json](S2.json) | File hashes, releases and projection information for the 33 public city datasets. |

The `split` column separates 3,617 human and 43,776 automatic development
pairs from the 851 test pairs. Another 45 human pairs excluded from scoring
after audit and three automatic pairs in test tiles are `refit_only`.
`dev_group` describes the development population and `group` the full fit.
The split assignments apply to this snapshot. New examples need their own
split and grouping decisions.

Model v1.2 uses the v1.1 inputs without Hong Kong: 208 verdicts, 176 of
them eligible pairs, and five network files. Its source terms prohibit
re-sale and require an indemnity. The other rows, their splits and groups
are unchanged.

## Label semantics

One person supplied all 4,902 pair verdicts. A pair verdict asks whether
the lines represent the same physical way and network role along their
overlap. A match can still lose to another link in the picker. The
[labels' README](https://github.com/OvertureMaps/overture-labels/blob/main/labels/transportation/road-matching/README.md)
describes the columns, the labeling rules and the separate link reviews,
which don't train the pair model.

## Update the parity examples

From `packages/overture_transportation_matcher`, regenerate the affected synthetic examples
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
uv run --locked --project ../../packages/overture_transportation_matcher python refresh.py /tmp/road-tables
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
and downloads missing ones from the public archive. The 187 objects total
2.89 GiB. For another mirror, pass `--base` with the HTTPS directory containing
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
