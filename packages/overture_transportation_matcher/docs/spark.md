# Find and link road pairs on Spark

## Prepare the runtime

Run `uv sync --locked` in the package directory to install the test stack
(Python 3.11, PySpark 3.5.4 and Sedona 1.9.1). Use Java 17. Run
`uv run python scripts/check_parity.py examples` for the local scoring and
link fixtures, or `uv run pytest` for the full suite including local Spark.

For a cluster, install the engine with one XGBoost build on the driver and
workers. The `spark` extra includes Python dependencies. Match PySpark, Sedona
and the JVM jars to your runtime. Use NumPy below 2 and PyArrow below 26
with Spark 3.5. Register Sedona SQL functions for candidate search. The
Sedona 1.9.1 shaded jar includes GraphFrames 0.11 for connected components.
Without GraphFrames, classic PySpark can use the fallback loop. Spark Connect
requires GraphFrames on the server.

Set a shared checkpoint directory for jobs that need to tolerate lost executors.
Without one the picker uses local checkpoints. With Spark Connect, configure
`spark.checkpoint.dir` on the server. Workers compile numerical kernels on
first use. Enable worker reuse to amortize compilation. Set
`OVERTURE_TRANSPORTATION_MATCHER_NUMBA_CACHE=1` before import to cache compiled code on disk
where the worker has writable storage.

## Build links

Supply `roads` and `segments` as Spark DataFrames with unique `id` and Sedona
`geometry` in longitude and latitude. Use road segments only or supply
`subtype`. See the [input reference](reference.md) for optional evidence.
Split lines crossing the antimeridian first, giving each piece its own ID.
The search pairs lines on the same side and can include farther pairs at high
latitudes. This example searches within 50 metres and writes the accepted
links to a new Parquet directory at `output_path`.

```python
import json

from overture_transportation_matcher.model import pinned_model_files
from overture_transportation_matcher.spark import (
    find_nearby_pairs,
    pick_links_by_tile,
    score_nearby_pairs,
)

pairs = find_nearby_pairs(roads, segments, radius_m=50)
model, manifest = pinned_model_files()
columns = [
    "geometry",
    "base_geometry",
    "class",
    "base_class",
    "base_subtype",
    "oneway",
    "base_oneway",
]
scores = score_nearby_pairs(
    pairs,
    model.decode("utf-8"),
    json.dumps(manifest),
    pass_through=[name for name in columns if name in pairs.columns],
)
scores.persist()
try:
    links = pick_links_by_tile(scores, roads=roads, segments=segments)
    links.write.parquet(output_path)
finally:
    scores.unpersist()
```

`pinned_model_files` downloads the model on the driver, as described in the
[package README](../README.md#model). Workers receive it as arguments and need
no network access.

The picker reads scores several times for workload checks and tile planning.
Persisting them lets Spark reuse the first computation of the spatial join
and model predictions. Keep the cache until the output action finishes.
For a restartable job, write the scores to Parquet and read them back instead.

Pass all scores to the picker. Passing the network tables also supplies
junctions on lines without candidates. Each tile screens its roads with
nearby lines, then workers resolve competitors across tiles by connected
component. Keep the halo at least twice the search radius and at least 103 m.
The defaults are 5 km tiles and a 250 m halo. For long edges and projection
limits see [tile assignment](../overture_transportation_matcher/tiles.py).

The picker refuses components over 200,000 candidates and lines with over
1,000 distinct pairs at or above the floor by default. Check for repeated
geometries or an overly broad search before raising these limits.
