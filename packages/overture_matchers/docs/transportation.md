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

Both tables are parquet with a unique `id` and a `geometry` LineString in longitude and latitude, as WKB or as a Sedona geometry. The other columns are optional evidence, described in the matcher's [input reference](../../overture_transportation_matcher/docs/reference.md): `names`, `class`, `subclass` and `oneway` on either table, and `subtype`, `road_flags` and `level_rules` on the segments. Segments whose `subtype` is given and is not `road` are never matched.

## Stages and outputs

| Stage | Output folder | Holds |
| --- | --- | --- |
| `pairing` | `pairs/type=segment` | One row per road and nearby segment, with both lines and their evidence columns, before scoring. It is a working table: large, and safe to delete once `scoring` is done. |
| `scoring` | `scores/type=segment` | One row per road and nearby segment, with the model's score, the overlap along both lines and the matcher's version columns. |
| `linking` | `links/type=segment` | The accepted links: `id`, `base_id` and the interval along each line (`start`, `end`, `base_start`, `base_end`). A road can link to several segments. |

Join on `links`, not on `scores`. A high score alone can link a bridge to the street under it, and the `linking` stage resolves such competing pairs across the network.

Workers receive the model from the driver and need no network access.

Before scoring, the job logs how many candidate segments each road has: the number of roads and pairs, and the median, 99th percentile and maximum per road. One road with very many candidates is the usual reason a scoring task runs much longer than the others. Scoring spreads the pairs over `spark.sql.shuffle.partitions` partitions.
