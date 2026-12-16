# Places job

`overture_matchers.places.job.PlacesMatchingJob` matches the `place` feature type. The shared params and run folder layout are in the [run reference](run-reference.md).

## Params

On top of the required params, `input` and `baseline` each need a `place` entry, and `modelJar` is required. Models that use cosine similarity features also need `embeddingsCacheTable`, pointing to a table with `field_type`, `input_hash` and `embedding` columns.

The job needs the `places` extra (`overture-matchers[places]`), which installs NumPy, RapidFuzz and XGBoost. The booster loads on the driver and on every Python worker, and a worker whose XGBoost version differs from the booster's fails the check.

## Stages

The stages run in order. Conflation runs metrics after assigning IDs; linkage ends at `assign_ids`. Later stages also read the outputs of earlier stages.

```mermaid
%%{init: {"theme": "dark", "flowchart": {"padding": 14}, "themeVariables": {"fontSize": "14px", "fontFamily": "Montserrat, Arial, sans-serif", "mainBkg": "#001A39", "nodeBorder": "#0EC1BD", "lineColor": "#4051CC", "primaryTextColor": "#FFFFFF", "edgeLabelBackground": "#001A39"}}}%%
flowchart LR
    classDef default rx:8,ry:8,stroke-width:0.75px
    I[input and baseline] --> S[setup]
    S -->|candidates, baseline| M[matching]
    M -->|conflation: matches| A[assign_ids]
    M -->|linkage: matches| L[assign_ids]
    A -->|final, fallout| X[metrics]
```

| Stage | Does | Outputs |
| --- | --- | --- |
| `setup` | Normalizes candidates and baseline, and attaches history matches when `matchHistory` is true. | `candidates`, `baseline` |
| `matching` | Pairs candidates without history matches with the baseline, keeps the pairs the blocking model accepts, and scores them. Conflation also pairs candidates with each other and clusters the accepted pairs. Linkage skips clustering. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `assign_ids` | In conflation, selects the best match in each cluster and assigns GERS IDs. In linkage, selects the best baseline match for each candidate. | `final`, `fallout`, `idMap` |
| `metrics` | Counts matches and churn in conflation. Skipped in linkage. | `metrics` (conflation only) |

`blocking` holds one row per kept pair. Each pair is a baseline record and a candidate, or, in conflation, two candidates, within the model's radius of each other. Rows carry both records' ids, providers and record types, and the columns the later features read.

`matches` holds one row per accepted pair, plus one `nomatch` row for each unpaired candidate. In conflation, `cluster_id` groups accepted pairs into connected components. In linkage, accepted pairs use the candidate's `id` as `cluster_id`. When `outputDebug` is true, `matching` also writes the accepted pairs to `matches_validated` before building `matches`.

The job sets `spark.sql.shuffle.partitions` to 1,920 when the session leaves it unset. Sedona's distance join also needs the spatial join settings the job applies at startup.

`final` holds the records with their IDs. In conflation, `fallout` lists the other candidates in each cluster. Each one points to the selected candidate it duplicates. `idMap` maps each selected candidate's `id` to the ID it was assigned. The stage fails if a candidate `id` is null or repeats.

In `linkage` mode, `matching` pairs candidates only against the baseline and skips connected-components clustering. `assign_ids` picks each candidate's highest-scoring `base_id` (preferring active baseline records, then breaking ties by ascending `base_id`), leaves unmatched candidates with a null `id`, and writes an empty `fallout` table. The `metrics` stage is skipped, and every input candidate produces one output row.

## Optional metrics inputs

The `metrics` stage also reads these inputs when a run has them. When one is missing or fails to load, the stage logs a warning and skips the metrics that need it. The stage reads the model jars only when the run has `scores/`.

| Input | Read from | Feeds |
| --- | --- | --- |
| `blocking_pairs` | `blocking/` in the run folder | Blocking metrics, and the relative match rate |
| `scores` | `scores/` in the run folder | Score metrics, and a sample of about 200 MB for the feature stats |
| Feature order | `modelJar` | Feature stats |
| Reference dataset | `modelTestsJar`, or `modelJar` when that param is unset. Copied to `places_matcher_model/` in the run folder | Feature drift against the model's reference data |
| Previous metrics | `previousMetricsPath` | Feature drift against a previous run |
