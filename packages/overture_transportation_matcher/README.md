# Overture transportation matcher

The matcher links road LineStrings to Overture transportation segments. It returns
the GERS ID and the stretch of each line where the two roads coincide. A source
road can span several segments. You supply the road data and the Overture
baseline. The trained model is downloaded on first use.

## Install

From this package directory with Python 3.11 or later, install one XGBoost build.

```sh
pip install ".[xgboost-cpu]"
```

Use `.[xgboost]` for the full build. The CPU extra selects the full build on
macOS. For a Spark deployment, see the [Spark guide](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/docs/spark.md).

## Model

The package pins one model by version and SHA-256 in
[pinned_model.json](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/overture_transportation_matcher/pinned_model.json)
and doesn't contain the model's files. `MatchModel.load_pinned()` downloads
`spark_model.json` and `spark_manifest.json` over HTTPS once, checks both hashes
and keeps them in your cache folder.

| To | Do this |
|---|---|
| Run without network access | Copy the two files to a folder and set `OVERTURE_TRANSPORTATION_MATCHER_MODEL` to it, or pass the folder to `load_pinned`. The hashes are still checked. |
| Use a mirror | Set `OVERTURE_TRANSPORTATION_MATCHER_MODEL` to the HTTPS folder that holds the two files. |
| Choose the cache folder | Set `OVERTURE_TRANSPORTATION_MATCHER_CACHE`. |
| Read from S3 or another store | Read the two files yourself and call `MatchModel.load(model_json, manifest)`. |
| Use another model | Call `MatchModel.load` with its files. It must have been trained on this package's feature version. |

## Match candidate pairs

This example uses one road and a segment covering half of it. Supply all the
candidates for an area together so the picker can resolve competing links.

```python
import pandas as pd
from shapely.geometry import LineString

from overture_transportation_matcher.links import pick_links
from overture_transportation_matcher.model import MatchModel
from overture_transportation_matcher.scoring import score_pairs

road = LineString([(-71.06, 42.36), (-71.056, 42.36)])
segment = LineString([(-71.06, 42.36), (-71.058, 42.36)])
pairs = pd.DataFrame(
    [
        {
            "id": "road-1",
            "geometry": road.wkb,
            "names": "Main Street",
            "base_id": "segment-7",
            "base_geometry": segment.wkb,
            "base_names": "Main Street",
        }
    ]
)
scores = score_pairs(
    pairs, MatchModel.load_pinned(), pass_through=["geometry", "base_geometry"]
)
links = pick_links(scores)
print(links[["id", "base_id", "start", "end", "base_start", "base_end"]])
```

Use the accepted links for joins. A high score alone can connect a bridge
to the street underneath it. Keep `physical_conflict` so the picker can reject
that pair when the source provides physical evidence.

## Modules

| Module | Purpose |
|---|---|
| `scoring`, `model` | Score candidate pairs with the pinned XGBoost model and calibration map |
| `projection`, `alignment` | Measure overlap in metres and return fractions along each line |
| `features`, `contract`, `geometry`, `names`, `road_classes`, `physical` | Compute the model inputs in feature order |
| `links`, `tiles` | Select compatible links in one area or across tiles |
| `spark` | Find candidates with Sedona, score them and select links across workers |

## Documentation

- [Inputs and link semantics](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/docs/reference.md)
- [Spark setup and usage](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/docs/spark.md)
- [Model card and evaluation](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/docs/model-card.md)
- [Training and data sources](https://github.com/OvertureMaps/matchers/blob/main/packages/overture_transportation_matcher/training/README.md)

## Credits

The engine comes from [Crosswalk](https://github.com/brad-richardson/crosswalk),
which will build on this package.
