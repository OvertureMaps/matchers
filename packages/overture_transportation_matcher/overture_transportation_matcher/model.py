# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Load the matching model and turn features into match probabilities."""

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.request import Request, urlopen

import numpy as np

from .contract import FEATURE_VERSION, MODEL_FEATURE_NAMES

if TYPE_CHECKING:
    import xgboost

#: Raised, as an ImportError, when a model is loaded without XGBoost installed.
MISSING_XGBOOST = (
    "loading the model needs XGBoost: install overture-transportation-matcher with the [xgboost] extra "
    "(the full build) or the [xgboost-cpu] extra (the CPU-only build), not both"
)


def _xgboost():
    """The xgboost module, imported when a model is loaded, not with this module.

    XGBoost comes from one of two extras, so the engine imports without it; loading a
    model without it raises an ImportError naming both extras.
    """
    try:
        import xgboost
    except ModuleNotFoundError as error:
        if error.name != "xgboost":
            raise
        raise ImportError(MISSING_XGBOOST) from error
    return xgboost


@dataclass(frozen=True)
class MatchModel:
    """The XGBoost model, and the calibration that makes its scores usable as probabilities.

    Attributes:
        booster: Reads a matrix with ``MODEL_FEATURE_NAMES`` columns.
        calibration_scores: Raw scores, ascending.
        calibration_probabilities: The probability at each of those scores.
        version: Names the model: a hash of its two files (``model_version``). Every score
            row carries it.
    """

    booster: "xgboost.Booster"
    calibration_scores: np.ndarray
    calibration_probabilities: np.ndarray
    version: str = "unknown"

    @classmethod
    def load_pinned(cls, source: str | os.PathLike[str] | None = None) -> "MatchModel":
        """Load the model this package was tested with (``pinned_model.json``).

        The package holds the model's version and hashes, not its files. They are read
        from ``source`` as in ``pinned_model_files``, and ``load`` checks them as it checks
        any other model.
        """
        return cls.load(*pinned_model_files(source))

    @classmethod
    def load(cls, model_json: bytes, manifest: Mapping[str, Any]) -> "MatchModel":
        """Load the model from its two files.

        Args:
            model_json: The contents of ``spark_model.json``.
            manifest: The parsed ``spark_manifest.json``.

        Raises:
            ImportError: If XGBoost isn't installed (``MISSING_XGBOOST``).
            ValueError: If the model file isn't the one the manifest names
                (``model_sha256``), the model wants other features than this package
                computes, was trained on another feature version, or was saved by a newer
                XGBoost, or the calibration isn't a monotone map into [0, 1]. Each would give
                wrong scores without an error.
        """
        xgboost = _xgboost()
        _check_digest(model_json, manifest)
        if tuple(manifest["features"]) != MODEL_FEATURE_NAMES:
            raise ValueError(
                "the model's features don't match overture_transportation_matcher.contract"
            )
        if manifest.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"the model was trained on feature version {manifest.get('feature_version')!r}, "
                f"this code computes {FEATURE_VERSION!r}"
            )
        saved_by = tuple(json.loads(model_json)["version"][:2])
        installed = tuple(int(part) for part in xgboost.__version__.split(".")[:2])
        if installed < saved_by or installed[0] != saved_by[0]:
            raise ValueError(
                f"XGBoost {installed} can't safely read a model from {saved_by}"
            )
        booster = xgboost.Booster({"nthread": 1})
        booster.load_model(bytearray(model_json))
        if booster.num_features() != len(MODEL_FEATURE_NAMES):
            raise ValueError("the model and its manifest have different feature counts")
        return cls(
            booster, *_calibration(manifest), model_version(model_json, manifest)
        )

    def predict_raw_scores(self, matrix: np.ndarray) -> np.ndarray:
        """Return the uncalibrated score per row, or NaN for rows without any feature."""
        scores = np.full(len(matrix), np.nan)
        usable = ~np.isnan(matrix).all(axis=1)
        if usable.any():
            scores[usable] = self.booster.inplace_predict(
                matrix[usable].astype(np.float32)
            )
        return scores

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Turn raw scores into the probability that the two roads are the same."""
        return np.interp(
            raw_scores, self.calibration_scores, self.calibration_probabilities
        )


# The manifest's key for the SHA-256 of the model file it goes with (``model_digest``).
MODEL_DIGEST_KEY = "model_sha256"


def model_digest(model_json: bytes) -> str:
    """The SHA-256 of a model file's bytes, in hex, as a manifest's ``model_sha256``."""
    return hashlib.sha256(bytes(model_json)).hexdigest()


def _check_digest(model_json: bytes, manifest: Mapping[str, Any]) -> None:
    """Refuse a model file other than the one the manifest was written for.

    Any booster with as many features would load and score, with the other's calibration.
    """
    digest = manifest.get(MODEL_DIGEST_KEY)
    if not isinstance(digest, str):
        raise ValueError(  # noqa: TRY004 - a missing digest, not a wrong type
            f"the manifest has no {MODEL_DIGEST_KEY}, so it can't be checked against the "
            "model file: add the model file's model_digest to it"
        )
    if digest != model_digest(model_json):
        raise ValueError(
            f"the model file isn't the one its manifest was written for ({MODEL_DIGEST_KEY} "
            "differs)"
        )


def _calibration(manifest: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The calibration knots, checked: a monotone map of raw scores into [0, 1].

    ``np.interp`` checks none of this, and returns nonsense for knots out of order.
    """
    calibration = manifest.get("calibration")
    try:
        scores = np.asarray(calibration["x_thresholds"], dtype=np.float64)
        probabilities = np.asarray(calibration["y_thresholds"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "the manifest's calibration must have x_thresholds and y_thresholds, lists of numbers"
        ) from error
    if scores.ndim != 1 or scores.shape != probabilities.shape or len(scores) == 0:
        raise ValueError(
            "the calibration's x_thresholds and y_thresholds must be lists of one length"
        )
    if not (np.isfinite(scores).all() and np.isfinite(probabilities).all()):
        raise ValueError("the calibration's thresholds must be finite numbers")
    if (np.diff(scores) <= 0).any():
        raise ValueError("the calibration's x_thresholds must increase")
    if (np.diff(probabilities) < 0).any():
        raise ValueError("the calibration's y_thresholds must not decrease")
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError(
            "the calibration's y_thresholds must be probabilities, from 0 to 1"
        )
    return scores, probabilities


# The model the package was tested with: its version, both files' size and SHA-256, and
# the HTTPS folder that holds one folder per model version. The package ships this pin
# and not the model, so a retrained model needs no code change beyond these hashes.
PINNED = "pinned_model.json"
MODEL_FILE = "spark_model.json"
MANIFEST_FILE = "spark_manifest.json"

# A folder or HTTPS URL that holds the pinned model's two files, in place of
# ``<base>/<version>`` from the pin: a mirror, or files copied to a machine without
# network access.
SOURCE_ENV = "OVERTURE_TRANSPORTATION_MATCHER_MODEL"
# Where downloads are kept, in place of the user's cache folder.
CACHE_ENV = "OVERTURE_TRANSPORTATION_MATCHER_CACHE"


def pinned_model() -> dict[str, Any]:
    """The pin: ``version``, ``base`` and, per file, ``bytes`` and ``sha256``."""
    return json.loads((files(__package__) / PINNED).read_text(encoding="utf-8"))


def pinned_model_files(
    source: str | os.PathLike[str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Return the pinned model's two files: the model's bytes and the parsed manifest.

    ``source`` and the errors are those of ``pinned_model_paths``.
    """
    model, manifest = pinned_model_paths(source)
    return model.read_bytes(), json.loads(manifest.read_text(encoding="utf-8"))


def pinned_model_paths(
    source: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path]:
    """Return local paths of the pinned model's two files, checked against the pin.

    Args:
        source: A folder or an HTTPS URL that holds ``spark_model.json`` and
            ``spark_manifest.json``. By default the ``OVERTURE_TRANSPORTATION_MATCHER_MODEL``
            environment variable, else ``<base>/<version>`` from the pin. Files from a URL
            are downloaded once and kept in the cache folder
            (``OVERTURE_TRANSPORTATION_MATCHER_CACHE``, else the user's cache folder). For a
            store this function can't read, such as S3, read the two files yourself and
            pass them to ``MatchModel.load``.

    Raises:
        ValueError: If a file's SHA-256 isn't the pinned one, or a URL isn't HTTPS.
        OSError: If a file can't be read or downloaded.
    """
    pin = pinned_model()
    if source is None:
        source = os.environ.get(SOURCE_ENV) or f"{pin['base']}/{pin['version']}"
    source = os.fspath(source)
    remote = "://" in source
    if remote and not source.startswith("https://"):
        raise ValueError(
            f"the model can be read from a folder or an HTTPS URL, not {source!r}"
        )
    folder = _cache_folder() / pin["version"] if remote else Path(source)
    paths = []
    for name in (MODEL_FILE, MANIFEST_FILE):
        digest = pin["files"][name]["sha256"]
        path = folder / name
        if remote and not _has_digest(path, digest):
            _download(f"{source.rstrip('/')}/{name}", path, digest)
        elif not remote and not _has_digest(path, digest):
            if not path.exists():
                raise FileNotFoundError(f"{path} doesn't exist")
            raise ValueError(
                f"{path} isn't the pinned model's {name} (SHA-256 differs from {PINNED})"
            )
        paths.append(path)
    return paths[0], paths[1]


def _cache_folder() -> Path:
    cache = os.environ.get(CACHE_ENV)
    if cache:
        return Path(cache)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "overture-transportation-matcher" / "models"


def _has_digest(path: Path, digest: str) -> bool:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == digest
    except OSError:
        return False


def _download(url: str, path: Path, digest: str) -> None:
    """Download ``url`` to ``path``, which appears only once its SHA-256 has been checked.

    Processes that download at once each write their own temporary file, and the last
    rename wins with the same bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "overture-transportation-matcher"})
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            with urlopen(request, timeout=600) as response:
                shutil.copyfileobj(response, out)
            out.flush()
            if not _has_digest(temporary, digest):
                raise ValueError(
                    f"the download of {url} isn't the pinned model's file (SHA-256 differs "
                    f"from {PINNED})"
                )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def model_version(model_json: bytes, manifest: Mapping[str, Any]) -> str:
    """Name a model by its contents: the first 12 hex digits of a SHA-256 of both files.

    The manifest counts because it holds the calibration. It is hashed in a canonical form
    (sorted keys), so the same model gets the same name however its manifest was written.
    Its ``model_sha256`` is left out: it only repeats the model file, which is hashed
    already, so adding it to a manifest doesn't rename the model.
    """
    digest = hashlib.sha256(bytes(model_json))
    digest.update(b"\0")
    named = {key: value for key, value in manifest.items() if key != MODEL_DIGEST_KEY}
    digest.update(json.dumps(named, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()[:12]
