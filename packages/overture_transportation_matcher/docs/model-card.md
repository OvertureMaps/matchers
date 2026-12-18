# Road matching model

The pinned XGBoost model v1.2 (`22bbe5a9efe1`) estimates whether two lines
represent the same road along their overlap. Each score depends only on that pair.
For a GERS join, use the [link picker](reference.md#scores-and-links). It checks
junctions and resolves competing matches across the network.

## Inputs and training

The model uses 34 features for alignment, shape, names and road classes.
Four additional features compare bridge, tunnel and level evidence. The
training data supply these only for OSM ways. For other sources, leave
`physical_domains` empty. The model uses a single isotonic calibration map
fitted on out-of-fold human predictions.

The [v1.2 recipe](../../../training/overture_transportation_matcher/README.md) fits 4,513
human-labelled pairs from 32 datasets and 43,779 automatic OSM pairs.
The two populations have equal total weight. It is the v1.1 recipe without
Hong Kong's 176 pairs, whose source terms prohibit re-sale and require an
indemnity. The manifest published with the model lists features, parameters,
calibration knots and the SHA-256 digest of the serialized booster. The
package [pins both files by hash](../README.md#model).

## Evaluation

| Question | Result | Scope |
|---|---|---|
| How well does it score pairs in familiar cities? | 94.5% precision, 92.4% recall | 851 held-out pairs scored by a development fit that excludes test tiles |
| Does pair scoring generalize across regions? | 0.897 F1 | Leave-one-region-out evaluation on 3,617 development pairs, pooled over the eight held-out regions |
| How well do final links agree with reviewed links? | 0.913 filtered edge F1 | Boston, a training city, measured with v1.1 |

The pair evaluations use raw scores of at least 0.5. The picker defaults
to a calibrated probability of 0.5. The published refit includes the test
tiles and has no independent holdout. The training script's `--evaluate`
reproduces the 851-pair tile evaluation above.

## Limits

- One person labelled all 4,902 human pairs, so the labels carry one
  reviewer's reading of ambiguous cases. The [labeling rules](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/docs/MATCHING_MERGING_RULES.md#labeling-contract)
  record how those were decided.
- North America contributes 561 of 851 test pairs. The model misses nine
  of 15 true matches in South America. Performance varies by region.
- The model has no Hong Kong labels. Development fits without them reported
  102 matches on Hong Kong's 173 development and test pairs, 41 of them
  wrong, and missed none.
  Hong Kong's roads carry no road class, so expect lower precision wherever
  classes are missing.
- The link figures here were measured with v1.1 and not again with v1.2.
  With v1.1, seven of 15 stacked-road negatives reach the probability cutoff.
  Preserve `physical_conflict` so the picker can reject them when evidence
  is available.
- Boston gives no estimate of final-link accuracy in an unseen city. Exact
  group agreement is 60.17% on mapped edge labels. The [review labels](https://github.com/OvertureMaps/overture-labels/tree/main/labels/transportation/road-matching)
  include human and LLM panel decisions. None of the six membership-only
  groups match exactly.

[v1.1 evaluation data and split hashes](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/research/v1_1_engine_2026-12/result.json)
· [Data sources and credits](../../../training/overture_transportation_matcher/sources.json)
