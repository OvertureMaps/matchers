# Crosswalk road matching engine

Crosswalk links road LineStrings to Overture transportation segments. It returns
the GERS ID and the stretch of each line where the two roads coincide. A source
road can span several segments. You supply the road data and the Overture
baseline. The package includes the trained model.

## Install

From this package directory with Python 3.11 or later, install one XGBoost build.

```sh
pip install ".[xgboost-cpu]"
```

Use `.[xgboost]` for the full build. The CPU extra selects the full build on
macOS. For a Spark deployment, see the [Spark guide](https://github.com/OvertureMaps/matchers/blob/main/packages/crosswalk_engine/docs/spark.md).

Use a separate environment from `crosswalk-py`. Both distributions install
the `crosswalk_engine` module and its model files. Installing or removing either
in a shared environment can overwrite or remove files used by the other.

## Match candidate pairs

This example uses one road and a segment covering half of it. Supply all the
candidates for an area together so the picker can resolve competing links.

```python
import pandas as pd
from shapely.geometry import LineString

from crosswalk_engine.links import pick_links
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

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
    pairs, MatchModel.load_bundled(), pass_through=["geometry", "base_geometry"]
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
| `scoring`, `model` | Score candidate pairs with the bundled XGBoost model and calibration map |
| `projection`, `alignment` | Measure overlap in metres and return fractions along each line |
| `features`, `contract`, `geometry`, `names`, `road_classes`, `physical` | Compute the model inputs in feature order |
| `links`, `tiles` | Select compatible links in one area or across tiles |
| `spark` | Find candidates with Sedona, score them and select links across workers |

## Documentation

- [Inputs and link semantics](https://github.com/OvertureMaps/matchers/blob/main/packages/crosswalk_engine/docs/reference.md)
- [Spark setup and usage](https://github.com/OvertureMaps/matchers/blob/main/packages/crosswalk_engine/docs/spark.md)
- [Model card and evaluation](https://github.com/OvertureMaps/matchers/blob/main/packages/crosswalk_engine/docs/model-card.md)
- [Training and data sources](https://github.com/OvertureMaps/matchers/blob/main/training/crosswalk_engine/README.md)
