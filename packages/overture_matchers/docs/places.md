# Places job

`overture_matchers.places.job.PlacesMatchingJob` matches the `place` feature type. The shared params and run folder layout are in the [run reference](run-reference.md).

## Params

On top of the required params, `input` needs a `place` entry, `baseline` needs a `place` entry in every mode except `candidate_candidate`, `candidateClusterMap` (when set in `candidate_baseline` mode) needs a `place` entry, and `modelJar` is required. Models that use cosine similarity features also need `embeddingsCacheTable`, pointing to a table with `field_type`, `input_hash` and `embedding` columns.

The job needs the `places` extra (`overture-matchers[places]`), which installs NumPy, RapidFuzz and XGBoost. The booster loads on the driver and on every Python worker, and a worker whose XGBoost version differs from the booster's fails the check.

## Stages

The stages run in order according to `mode`: `conflation` and `candidate_baseline` run full matching through `assign_ids` and `metrics`, `linkage` stops at `matches/`, and `candidate_candidate` runs a baseline-free candidate deduplication pipeline that stops without generating new IDs. Later stages also read the outputs of earlier stages.

```mermaid
%%{init: {"theme": "dark", "flowchart": {"padding": 14}, "themeVariables": {"fontSize": "14px", "fontFamily": "Montserrat, Arial, sans-serif", "mainBkg": "#001A39", "nodeBorder": "#0EC1BD", "lineColor": "#4051CC", "primaryTextColor": "#FFFFFF", "edgeLabelBackground": "#001A39"}}}%%
flowchart LR
    classDef default rx:8,ry:8,stroke-width:0.75px
    I[input and baseline] --> S[setup]
    S -->|conflation: candidates, baseline| M[matching]
    S -->|candidate_baseline: candidates, baseline| CB[match_candidate_baseline]
    S -->|linkage: candidates, baseline| L[match_by_linkage]
    M -->|matches| A[assign_ids]
    CB -->|matches| A
    A -->|final, fallout| X[metrics]
    IC[input only] --> SC[setup_candidates]
    SC -->|candidate_candidate: candidates, baseline| CC[match_candidate_candidate]
    CC -->|matches| CL[select_candidate_clusters]
    CL -->|final, candidate_cluster_map| XC[metrics_candidate_candidate]
```

| Stage | Does | Outputs |
| --- | --- | --- |
| `setup` | Normalizes candidates and baseline, and attaches history matches when `matchHistory` is true. When `candidateCandidateRunPath` is set, unions the candidates dropped in that run from its `candidates/` output with null `base_ids` without re-normalizing them. | `candidates`, `baseline` |
| `setup_candidates` | `candidate_candidate` only. Normalizes candidates without reading a baseline or joining history, and writes an empty `baseline` with the `prepare_baseline` schema. | `candidates`, `baseline` |
| `matching` | `conflation` only. Pairs candidates without history matches with the baseline and with each other (candidate–baseline, candidate–candidate, and baseline–baseline), keeps the pairs the blocking model accepts, scores them, and clusters the accepted pairs into matches and singletons. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `match_candidate_candidate` | `candidate_candidate` only. Pairs candidates against each other, keeps the pairs the blocking model accepts, scores them, and clusters the accepted pairs into matches and singletons. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `match_candidate_baseline` | `candidate_baseline` only. Pairs candidates without history matches against the baseline (and optionally baseline–baseline pairs when `includeBaselineBaseline` is true, never candidate–candidate pairs), keeps the pairs the blocking model accepts, scores them, and clusters the accepted pairs into matches and singletons. When `candidateCandidateRunPath` is set, only surviving candidates from that run are blocked and scored against the baseline, and the prior candidate–candidate match edges are unioned before clustering so `matches` contains unified clusters across all original candidates. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `match_by_linkage` | `linkage` only. Pairs candidates without history matches only against the baseline, scores them, and selects each candidate's single best `base_id` without clustering. | `blocking`, `scores`, `matches_validated` (when `outputDebug` is true), `matches` |
| `select_candidate_clusters` | `candidate_candidate` only. Selects one representative candidate per cluster without generating new IDs, filtering raw candidates to the selected IDs and writing the full `id -> selected_id` cluster map. | `final`, `candidate_cluster_map` |
| `assign_ids` | `conflation` and `candidate_baseline`. Selects the best match in each cluster and assigns GERS IDs. When `candidateClusterMap` or `candidateCandidateRunPath` is set in `candidate_baseline` mode, composes candidate–candidate duplicates transitively into `fallout`. | `final`, `fallout`, `idMap` |
| `metrics` | `conflation` and `candidate_baseline`. Counts matches and churn (over all original candidates when `candidateCandidateRunPath` is set). | `metrics` |
| `metrics_candidate_candidate` | `candidate_candidate` only. Runs the candidate-only subset of places metrics (candidate counts, candidate duplicate shares, cluster stats, blocking, score distribution, and feature stats). | `metrics` |

`blocking` holds one row per kept pair, oriented by `id < base_id` in `conflation` and `candidate_candidate` modes, and `id <= base_id` for cross-side pairs in `candidate_baseline` and `linkage` modes (allowing a candidate and baseline that share an ID) so blocking and scoring see the same pair order. `conflation` includes candidate–baseline, candidate–candidate, and baseline–baseline pairs within the model's radius; `candidate_candidate` includes only candidate–candidate pairs; `candidate_baseline` includes candidate–baseline pairs plus baseline–baseline pairs when `includeBaselineBaseline` is true; `linkage` includes only candidate–baseline pairs. Rows carry both records' ids, providers and record types, and the columns the later features read.

`matches` holds the match results. In `conflation`, `candidate_candidate`, and `candidate_baseline` modes, it holds one row per accepted pair, grouped into connected components with `cluster_id`, plus one `nomatch` row for each unpaired candidate. In `linkage`, it holds one row per input candidate: the single best baseline match (preferring active baseline records, then highest `composite_score`, then descending `base_id` and `base_provider`) with the candidate's `id` as `cluster_id`, or a `nomatch` row with a null `base_id`, and fails if a candidate `id` is null or repeats. When `outputDebug` is true, matching also writes the accepted pairs to `matches_validated` before building `matches`.

The job sets `spark.sql.shuffle.partitions` to 1,920 when the session leaves it unset. Sedona's distance join also needs the spatial join settings the job applies at startup.

In `conflation` and `candidate_baseline` modes, `final` holds the records with their assigned GERS IDs, `fallout` lists the other candidates in each cluster pointing to the selected candidate they duplicate, and `idMap` maps each selected candidate's `id` to the ID it was assigned. When `candidateClusterMap` or `candidateCandidateRunPath` is supplied to a `candidate_baseline` run, `input` must match the map's distinct `selected_id` values (validated before `setup` runs), and `fallout` includes both candidate–candidate duplicates and candidate–baseline duplicates resolved transitively to their final surviving candidate `id`. With `candidateCandidateRunPath`, `candidates/` also includes the candidates dropped during candidate–candidate matching (carried forward without re-running normalization) and `matches/` contains unified clusters spanning both the prior candidate–candidate edges and the new candidate–baseline (and optional baseline–baseline) edges. The stage fails if a candidate `id` is null or repeats.

In `candidate_candidate` mode, `final` holds the selected raw candidate records with their original IDs and schema unchanged (no new IDs are generated), and `candidate_cluster_map` maps every input candidate `id` (including singletons, where `id == selected_id`) to its cluster's `selected_id` and `cluster_id`.

## Optional metrics inputs

The `metrics` and `metrics_candidate_candidate` stages also read these inputs when a run has them. When one is missing or fails to load, the stage logs a warning and skips the metrics that need it. The stages read the model jars only when the run has `scores/`.

| Input | Read from | Feeds |
| --- | --- | --- |
| `blocking_pairs` | `blocking/` in the run folder | Blocking metrics, and the relative match rate |
| `scores` | `scores/` in the run folder | Score metrics, and a sample of about 200 MB for the feature stats |
| Feature order | `modelJar` | Feature stats |
| Reference dataset | `modelTestsJar`, or `modelJar` when that param is unset. Copied to `places_matcher_model/` in the run folder | Feature drift against the model's reference data |
| Previous metrics | `previousMetricsPath` | Feature drift against a previous run |
