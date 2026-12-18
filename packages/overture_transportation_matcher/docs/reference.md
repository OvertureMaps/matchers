# Road matching reference

## Inputs

Each [pandas pair](../overture_transportation_matcher/scoring.py) has a source `id` and
`geometry`, and an Overture segment `base_id` and `base_geometry`. Each ID
identifies one line in its network. The picker uses text for tie-breaking
and group IDs. Keep IDs unique as text within each network. For example,
the picker rejects a column containing both integer `1` and string `"1"`.
Use WKB LineStrings in longitude and
latitude, as bytes or hex. Restrict the baseline to roads or include
`base_subtype`. A pair with a known non-road subtype or an unusable line
keeps its identifiers and versions with missing scores. The scorer rejects
coordinates outside the longitude and latitude ranges.

- Optional evidence includes `names`, `class` and `subclass` and their
  `base_` equivalents. Names accept strings or Overture names structs.
- For OSM ways, set `physical_domains` to `"bridge,tunnel,layer"`. An absent
  tag within a declared domain means no bridge, no tunnel or layer zero.
  With the pinned model, leave domains empty for every other source.
  The model learns these features only from OSM ways, and supplying them
  on city roads reduces recall.
- Baseline `base_road_flags` and `base_level_rules` apply to the overlap.
  Whole-line `base_bridge`, `base_tunnel` and `base_layer` are alternatives
  when ranges are unavailable. See [physical comparisons](../overture_transportation_matcher/physical.py).
- In [Spark](spark.md) the two input tables each use unprefixed names.
  The candidate search supplies the `base_` prefixes and converts geometry to WKB.

## Scores and links

`score_pairs` measures each pair in the segment's UTM zone. The intervals
`start` to `end` and `base_start` to `base_end` are fractions along each
respective projected line in its stored order. Interpolate in that projection.
`is_reversed` indicates opposite directions. A fraction measured in metres can
locate a different point on a line measured in degrees.

Each pair has one interval on each line, trimmed at the ends to where the lines
stay close and parallel. Where the lines separate in the middle and rejoin, as
in a gentle bulge, the interval spans the separation, and the shape features
(Hausdorff distance, lateral offset) measure it for the score. Where a detour
makes one line much longer, the interval ends where the detour starts, and the
stretch after it is not reported.

The [link picker](../overture_transportation_matcher/links.py) needs the geometries and all
candidate rows, including low scores. Pass through classes, subtype and
direction columns when present. Use `forward` and `backward` relative to
each line for `oneway` and `base_oneway`. Convert raw OSM directions first.
A missing value in an existing direction column means two-way. Omitting
the source column leaves direction unknown and disables linking one road to
both carriageways.

By default the picker rejects stacked roads flagged by `physical_conflict`
even above the 0.5 calibrated probability floor. It filters junction slivers
and competing matches and can return multiple segments per road. Set
`network_kind="sidewalks"` for sidewalk inventories to reject known vehicle
road classes. Use `keep_dropped=True` and inspect `drop_reason` to diagnose
rejections. Join accepted links by `id` and `base_id`. The `group` column
describes a set of linked lines and can change with its membership.

## Versions in the output

Score rows carry the engine contract version (`engine_version`), the model
and manifest digest prefix (`model_version`) and the feature schema version
(`feature_version`). The distribution version comes from the package's Git tags.
See the [model card](model-card.md) for inputs, evaluation and limitations.
