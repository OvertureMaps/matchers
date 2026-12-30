# Run reference

This page lists the params every job takes and the folder layout every run writes. The commands that start a run are in the [package README](../README.md#run), and the reasoning behind the layout is in [How reruns work](reruns.md).

## Job params

Params keep the Scala matchers' argument names, so Scala argument sets work unchanged. Params outside this table are ignored.

| Param | Required | Meaning |
| --- | --- | --- |
| `outputPath` | Yes | The run folder. Every output, the stage markers and `config.json` sit inside it. |
| `input` | Yes | Incoming records, as a map of feature type to one parquet path or a list of paths. Accepts a dict or a JSON string. |
| `baseline` | Except `candidate_candidate` | Baseline records, in the same shape as `input`. Required in `conflation`, `linkage`, and `candidate_baseline` modes; setting it in `candidate_candidate` mode is an error. |
| `provider` | Yes | The data provider of the incoming records. |
| `baselineProvider` | No | Places only. The provider to stamp on a baseline that has no `provider` column, such as a Places release. Required when the baseline has no `provider` column, and an error when it has one or when `mode` is `candidate_candidate`. |
| `matchHistory` | No | Whether candidates with history matches skip scoring. Defaults to `true`. Accepts a boolean or the strings `true` and `false`. |
| `outputDebug` | No | Places only. Whether matching stages write the `matches_validated` checkpoint. Defaults to `true`. Accepts a boolean or the strings `true` and `false`. |
| `modelJar` | Places only | The `places-matcher-model` jar. |
| `modelTestsJar` | No | Places only. The model's `-tests` jar, which holds the reference dataset. The `metrics` and `metrics_candidate_candidate` stages read the reference dataset from this jar when the param is set, and from `modelJar` otherwise. |
| `blockingResolution` | No | Places only. The quadkey zoom, from 1 to 23, for `blocking_keys` and `signature`. Defaults to 16. |
| `mode` | No | Places only. Matching mode: `conflation` (default), `linkage`, `candidate_candidate`, or `candidate_baseline`. In `linkage` mode, candidates only match against the baseline, each candidate keeps its single best `base_id` (or `nomatch` with a null `base_id`) in `matches/`, and `assign_ids` and `metrics` are skipped. In `candidate_candidate` mode, candidates match and cluster against each other without a baseline and without generating new IDs, writing deduplicated candidates to `final/` and a full `id -> selected_id` cluster map to `candidate_cluster_map/`. In `candidate_baseline` mode, candidates match against the baseline (with baseline–baseline pairs excluded by default), then run `assign_ids` and `metrics`. |
| `includeBaselineBaseline` | No | Places only, `candidate_baseline` mode only. Whether `match_candidate_baseline` also includes baseline–baseline pairs alongside candidate–baseline pairs. Defaults to `false`. Accepts a boolean or the strings `true` and `false`. Setting it to `true` outside `candidate_baseline` mode is an error. |
| `candidateClusterMap` | No | Places only, `candidate_baseline` mode only. Path map (same shape as `input`) pointing to the `candidate_cluster_map/` output of a prior `candidate_candidate` run. When set, `input` must be that run's deduplicated `final/` candidates, and `assign_ids` composes candidate–candidate duplicates transitively into `fallout/`. Setting it outside `candidate_baseline` mode or alongside `candidateCandidateRunPath` is an error. |
| `candidateCandidateRunPath` | No | Places only, `candidate_baseline` mode only. Output folder of a prior `candidate_candidate` run. When set, `input` must be that run's deduplicated `final/` candidates. The job reads `candidate_cluster_map/`, `candidates/`, and `matches/` from that folder so `setup` carries forward the candidates dropped during candidate–candidate matching without re-normalizing them, `match_candidate_baseline` blocks and scores only surviving candidates against the baseline while unioning the prior candidate–candidate edges into unified `matches/`, `assign_ids` writes composed `fallout/`, and `metrics` counts against all original candidates. Setting it outside `candidate_baseline` mode or alongside `candidateClusterMap` is an error. |
| `embeddingsCacheTable` | No | Places only. Table holding name and taxonomy embeddings, with `field_type`, `input_hash` and `embedding` columns. Required when the scoring model uses cosine similarity features. |
| `previousMetricsPath` | No | A previous run's metrics. Places only. The `metrics` and `metrics_candidate_candidate` stages compare this run's score features against them. When the param is unset, that comparison is skipped. |

`s3://` paths in `outputPath`, `input`, `baseline`, `candidateClusterMap`, `candidateCandidateRunPath`, `previousMetricsPath`, `modelJar` and `modelTestsJar` are rewritten to `s3a://`, the scheme that works on every Spark platform with hadoop-aws. Trailing slashes on `outputPath` and `candidateCandidateRunPath` are dropped.

## Spark conf

Places jobs also need `spark.sedona.libpostal.dataDir` set to the libpostal v1.0.0 data. It is Spark conf, not a job param, and it must be set when the job launches. Sedona reads it on the workers, which never see a `spark.conf.set` made at runtime. Remote paths need Sedona 1.9.0 or later, and `s3://` URIs are rewritten to `s3a://` before shipping.

`spark.sedona.libpostal.dataDir` accepts three forms:

- A local path or `file://` URI to an unpacked data directory, read directly from disk. Archives only work as remote URIs because Sedona reads local paths directly instead of looking them up in `SparkFiles`.
- A remote archive URI ending in `.tar.gz`, `.tgz`, `.tar`, `.zip`, or `.jar`, shipped and unpacked on every node with `sc.addArchive`. Pack the archive flat so `address_expansions/`, `address_parser/`, and `language_classifier/` sit at the archive root without a top-level wrapper folder. Omit `#alias` fragments from `spark.sedona.libpostal.dataDir`, because Sedona looks up the URI path basename via `SparkFiles.get`.
- A remote directory URI, shipped with `sc.addFile(..., recursive=True)`.

If `spark.archives` or `sc.addArchive` already supplies an archive whose `#alias` (or filename, when `#alias` is omitted) matches the basename of `spark.sedona.libpostal.dataDir`, the job skips shipping it again.

## Run folder

Every run writes zstd parquet under `outputPath`, one folder per output and feature type:

```text
<outputPath>/
  config.json                                     the run's settings, the libpostal data dir and library versions
  <output>/type=<feature_type>/                   one stage output
  _completed_stages/<stage>/type=<feature_type>   marker written after a stage's outputs
  places_matcher_model/                           places only: the model's reference dataset, copied from a model jar
```

The output folder names match the Scala matchers' layout. Each job's page lists the job's stages and outputs.