# Transportation job

`overture_matchers.transportation.job.TransportationMatchingJob` links road lines to Overture transportation segments. The matching itself is in the [overture-transportation-matcher](../../overture_transportation_matcher/README.md) package. This job reads the inputs, runs the matcher's Spark functions as three resumable stages and writes the run folder.

Install the `transportation` extra to run it:

```sh
uv add 'overture-matchers[transportation]'
```

## Params

The job takes the [shared params](run-reference.md#job-params). `input` and `baseline` each need a `segment` entry.

| Param | Meaning for this job |
| --- | --- |
| `input` | The road lines to match, under the `segment` key. |
| `baseline` | The Overture segments, under the `segment` key. |
| `modelPath` | A folder holding `spark_model.json` and `spark_manifest.json`, read through Hadoop, so it can be on S3. When unset, the driver downloads the model that overture-transportation-matcher pins and checks its SHA-256. |
| `searchRadiusM` | How far from a road to look for segments, in metres. Defaults to 50. Above 125, the job widens the link picker's halo to twice the radius, which the picker needs to see every candidate of a road. |

The job does not read `provider` or the places-only params.

## Inputs

Both tables are parquet with a unique `id` and a `geometry` LineString in longitude and latitude, as WKB or as a Sedona geometry. The other columns are optional evidence, described in the matcher's [input reference](../../overture_transportation_matcher/docs/reference.md): `names`, `class`, `subclass` and `oneway` on either table, and `road_flags` and `level_rules` on the segments.

### Subtypes

Either table can have Overture's `subtype` (`road`, `rail` or `water`). A line without one, or in a table without the column, is a road. The job matches each subtype on its own: a rail line is paired only with rail segments, and a road only with road segments, each as a separate network. A railway is never linked to the road beside it, and a level crossing does not split the road. The `pairs`, `scores` and `links` outputs have a `subtype` column that says which.

When the input has rail or water lines, the baseline needs the `subtype` column, and the job stops if it has none.

The model was trained on labels for roads only. Rail and water are matched with the same model and have no labels, so treat those links as untested.

## Stages and outputs

| Stage | Output folder | Holds |
| --- | --- | --- |
| `pairing` | `pairs/type=segment` | One row per road and nearby segment, with both lines and their evidence columns, before scoring. It is a working table and large. A rerun reads it again, so keep it until the run has finished. |
| `scoring` | `scores/type=segment` | One row per road and nearby segment, with the model's score, the overlap along both lines and the matcher's version columns. |
| `scoring` | `skipped/type=segment` | The pairs left out of scoring and link picking, with `id`, `base_id`, `subtype` and a `reason`. See [Lines too wide to measure](#lines-too-wide-to-measure). |
| `linking` | `links/type=segment` | The accepted links: `id`, `base_id` and the interval along each line (`start`, `end`, `base_start`, `base_end`). A road can link to several segments. |

Join on `links`, not on `scores`. A high score alone can link a bridge to the street under it, and the `linking` stage resolves such competing pairs across the network.

Workers receive the model from the driver and need no network access.

Before scoring, the job prints how many candidate segments each road has: the number of roads and pairs, and the median, 99th percentile and maximum per road. One road with very many candidates is the usual reason a scoring task runs much longer than the others. Scoring spreads the pairs over `spark.sql.shuffle.partitions` partitions, unless they were written in more.

## Lines too wide to measure

The link picker measures each pair in metres in the UTM zone of its road's first point. It can't measure a pair whose road or segment reaches more than 1,000 km east or west of that zone's central meridian: lengths there are over 1.2% too long. A ferry route across an ocean is the usual case.

The job leaves those pairs out before scoring, so their lines get no link from them, and writes them to `skipped/type=segment` with the reason `too_wide`. Check that output after a run: to match such a line, split it into shorter lines first, or match it by ID.
