# Crosswalk road matching model

The bundled XGBoost model `2adb6e1650cc` estimates whether two lines represent
the same road along their overlap. Each score depends only on that pair.
For a GERS join, use the [link picker](reference.md#scores-and-links). It checks
junctions and resolves competing matches across the network.

## Inputs and training

The model uses 34 features for alignment, shape, names and road classes.
Four additional features compare bridge, tunnel and level evidence. The
training data supply these only for OSM ways. For other sources, leave
`physical_domains` empty. The model uses a single isotonic calibration map
fitted on out-of-fold human predictions.

The [v1.1 recipe](../../../training/crosswalk_engine/README.md) fits 4,689
human-labelled pairs from 33 datasets and 43,779 automatic OSM pairs.
The two populations have equal total weight. The [manifest](../crosswalk_engine/_model/spark_manifest.json)
lists features, parameters, calibration knots and the SHA-256 digest of
the serialized booster. Inference uses both packaged files offline.

## Evaluation

| Question | Result | Scope |
|---|---|---|
| How well does it score pairs in familiar cities? | 92.9% precision, 93.1% recall | 881 held-out pairs scored by a development fit that excludes test tiles |
| Does pair scoring generalize across regions? | 0.893 F1 | Leave-one-region-out evaluation on 3,760 development pairs |
| How well do final links agree with reviewed links? | 0.913 filtered edge F1 | Boston, a training city |

The pair evaluations use raw scores of at least 0.5. The picker defaults
to a calibrated probability of 0.5. The packaged refit includes the test
tiles and has no independent holdout.

The manifest's `holdout_metrics` describe a separate reporting fit with
958 pairs held out by segment group. The training script's `--evaluate`
reproduces the 881-pair tile evaluation above.

## Limits

- One person labelled all 5,110 human pairs, so the labels carry one
  reviewer's reading of ambiguous cases. The [labeling rules](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/docs/MATCHING_MERGING_RULES.md#labeling-contract)
  record how those were decided.
- North America contributes 561 of 881 test pairs. The model misses eight
  of 15 true matches in South America. Performance varies by region.
- Seven of 15 stacked-road negatives reach the probability cutoff. Preserve
  `physical_conflict` so the picker can reject them when evidence is available.
- Boston gives no estimate of final-link accuracy in an unseen city. Exact
  group agreement is 60.17% on mapped edge labels. The [review labels](../../../training/crosswalk_engine/README.md#label-semantics)
  include human and LLM panel decisions. None of the six membership-only
  groups match exactly.

[Evaluation data and split hashes](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/research/v1_1_engine_2026-12/result.json)
· [Data sources and credits](../../../training/crosswalk_engine/sources.json)
