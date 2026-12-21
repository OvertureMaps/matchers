# Places job

`overture_matchers.places.job.PlacesMatchingJob` matches the `place` feature type. The shared params and run folder layout are in the [run reference](run-reference.md).

## Params

On top of the required params, `input` and `baseline` each need a `place` entry, and `modelJar` is required. Models that use cosine similarity features also need `embeddingsCacheTable`, pointing to a table with `field_type`, `input_hash` and `embedding` columns.

The job needs the `places` extra (`overture-matchers[places]`), which installs NumPy, RapidFuzz and XGBoost. The booster loads on the driver and on every Python worker, and a worker whose XGBoost version differs from the booster's fails the check.

## Stages

The stages run in order. Conflation runs `setup`, `matching`, `assign_ids`, and `metrics`. Linkage runs `setup` and `match_by_linkage`, then stops at `matches/`. Later stages also read the outputs of earlier stages.

```mermaid
%%{init: {"theme": "dark", "flowchart": {"padding": 14}, "themeVariables": {"fontSize": "14px", "fontFamily": "Montserrat, Arial, sans-serif", "mainBkg": "#001A39", "nodeBorder": "#0EC1BD", "lineColor": "#4051CC", "primaryTextColor": "#FFFFFF", "edgeLabelBackground": "#001A39"}}}%%
flowchart LR
    classDef default rx:8,ry:8,stroke-width:0.75px
    I[input and baseline] --> S[setup]
    S -->|conflation: candidates, baseline| M[matching]
    S -->|linkage: candidates, baseline| L[match_by_linkage]
    M -->|matches| A[assign_ids]
    A -->|final, fallout| X[metrics]
```

| Stage | Does | Outputs |
| --- | --- | --- |
| `setup` | Normalizes candidates and baseline, and attaches history matches when `matchHistory` is true. | `candidates`, `baseline` |
| `matching` | Conflation only. Pairs candidates without history matches with the baseline and with each other, keeps the pairs the blocking model accepts, scores them, and clusters the accepted pairs into matches and singletons. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `match_by_linkage` | Linkage only. Pairs candidates without history matches only against the baseline, scores them, and selects each candidate's single best `base_id` without clustering. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `assign_ids` | Conflation only. Selects the best match in each cluster and assigns GERS IDs. | `final`, `fallout`, `idMap` |
| `metrics` | Conflation only. Counts matches and churn. | `metrics` |

`blocking` holds one row per kept pair, oriented by `id < base_id` in conflation and `id <= base_id` in linkage (allowing a candidate and baseline that share an ID) so blocking and scoring see the same pair order. Conflation includes candidate–baseline, candidate–candidate, and baseline–baseline pairs within the model's radius; linkage includes only candidate–baseline pairs. Rows carry both records' ids, providers and record types, and the columns the later features read.

`matches` holds the match results. In conflation, it holds one row per accepted pair, grouped into connected components with `cluster_id`, plus one `nomatch` row for each unpaired candidate. In linkage, it holds one row per input candidate: the single best baseline match (preferring active baseline records, then highest `composite_score`, then descending `base_id` and `base_provider`) with the candidate's `id` as `cluster_id`, or a `nomatch` row with a null `base_id`, and fails if a candidate `id` is null or repeats. When `outputDebug` is true, matching also writes the accepted pairs to `matches_validated` before building `matches`.

The job sets `spark.sql.shuffle.partitions` to 1,920 when the session leaves it unset. Sedona's distance join also needs the spatial join settings the job applies at startup.

`final` holds the records with their IDs, and `fallout` lists the other candidates in each cluster. Each one points to the selected candidate it duplicates. `idMap` maps each selected candidate's `id` to the ID it was assigned. The stage fails if a candidate `id` is null or repeats.

## Optional metrics inputs

The `metrics` stage also reads these inputs when a run has them. When one is missing or fails to load, the stage logs a warning and skips the metrics that need it. The stage reads the model jars only when the run has `scores/`.

| Input | Read from | Feeds |
| --- | --- | --- |
| `blocking_pairs` | `blocking/` in the run folder | Blocking metrics, and the relative match rate |
| `scores` | `scores/` in the run folder | Score metrics, and a sample of about 200 MB for the feature stats |
| Feature order | `modelJar` | Feature stats |
| Reference dataset | `modelTestsJar`, or `modelJar` when that param is unset. Copied to `places_matcher_model/` in the run folder | Feature drift against the model's reference data |
| Previous metrics | `previousMetricsPath` | Feature drift against a previous run |
