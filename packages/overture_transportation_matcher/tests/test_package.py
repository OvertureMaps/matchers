# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""The package must work on its own, from a wheel or a copied folder."""

import ast
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pytest
from helpers import ENGINE

from overture_transportation_matcher.contract import MODEL_FEATURE_NAMES
from overture_transportation_matcher.model import (
    MODEL_FILE,
    SOURCE_ENV,
    pinned_model_files,
    pinned_model_paths,
)

MODULES = sorted((ENGINE / "overture_transportation_matcher").glob("*.py"))


def test_contract_matches_the_pinned_model():
    assert list(MODEL_FEATURE_NAMES) == pinned_model_files()[1]["features"]


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.stem)
def test_imports_only_declared_dependencies(path):
    project = tomllib.loads((ENGINE / "pyproject.toml").read_text())["project"]
    # Either XGBoost extra gives the `xgboost` module (test_either_xgboost_extra_will_do).
    dependencies = [
        *project["dependencies"],
        *project["optional-dependencies"]["xgboost"],
    ]
    if path.stem in {"spark", "_spark_fallback"}:
        # py4j is pyspark's own dependency, its bridge to the JVM.
        dependencies += [*project["optional-dependencies"]["spark"], "py4j"]
    # Distributions whose module has another name.
    modules = {
        "graphframes-py": "graphframes",
        "typing-extensions": "typing_extensions",
    }
    declared = {dependency.split(">")[0].split("[")[0] for dependency in dependencies}
    declared = {modules.get(name, name) for name in declared}
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported - set(sys.stdlib_module_names) <= declared


def test_either_xgboost_extra_will_do():
    """xgboost and xgboost-cpu install the same module: each extra must accept the same
    versions, and neither may be a plain dependency, which would install both."""
    project = tomllib.loads((ENGINE / "pyproject.toml").read_text())["project"]
    names = {"xgboost", "xgboost-cpu"}
    for dependency in project["dependencies"]:
        assert dependency.split(">")[0] not in names, dependency
    for extra in ("xgboost", "xgboost-cpu"):
        requirements = project["optional-dependencies"][extra]
        assert requirements
        for requirement in requirements:
            name, rest = requirement.split(">", 1)
            assert name in names, requirement
            assert rest.split(";")[0].strip() == "=3.2,<4", requirement


def test_without_xgboost_it_imports_and_loading_names_both_extras(tmp_path):
    """XGBoost comes from an extra: without it the engine imports, and loading a model
    raises an ImportError that names both extras."""
    code = """
import sys
sys.modules["xgboost"] = None  # as if neither extra were installed
import overture_transportation_matcher.features, overture_transportation_matcher.links, overture_transportation_matcher.scoring
from overture_transportation_matcher.model import MatchModel
try:
    MatchModel.load_pinned()
except ImportError as error:
    message = str(error)
    assert "[xgboost]" in message and "[xgboost-cpu]" in message, message
    assert isinstance(error.__cause__, ModuleNotFoundError), error.__cause__
else:
    raise AssertionError("the model loaded without xgboost")
"""
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "numba")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_runs_from_a_copied_folder(tmp_path):
    (tmp_path / "copied").symlink_to(ENGINE / "overture_transportation_matcher")
    code = """
import sys
import copied.contract
assert not {"numba", "numpy", "shapely"} & set(sys.modules), "the contract must stay light"
from shapely import LineString
from copied.features import Roads, compute_features
line = Roads([LineString([(0, 0), (100, 0)])])
assert compute_features(line, line).alignments[0].overture_coverage > 0.99
assert not {"crosswalk", "overture_transportation_matcher", "pandas", "geopandas"} & set(sys.modules)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_a_copied_folder_finds_its_pinned_model(tmp_path):
    (tmp_path / "copied").symlink_to(ENGINE / "overture_transportation_matcher")
    code = """
from copied.model import MatchModel
model = MatchModel.load_pinned()
assert len(model.version) == 12
import sys
assert not {"crosswalk", "overture_transportation_matcher"} & set(sys.modules)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_the_wheel_carries_the_pin_and_no_model():
    """Check package discovery and that the wheel holds the pin, not the model's files."""
    engine = tomllib.loads((ENGINE / "pyproject.toml").read_text())
    config = engine["tool"]["setuptools"]
    assert config["packages"]["find"]["include"] == ["overture_transportation_matcher*"]
    assert config["package-data"]["overture_transportation_matcher"] == [
        "pinned_model.json"
    ]
    data = [
        p.name
        for p in (ENGINE / "overture_transportation_matcher").rglob("*.json")
        if "__pycache__" not in p.parts
    ]
    assert data == ["pinned_model.json"]


def _model_folder(tmp_path: Path) -> Path:
    """Copies of the pinned model's two files, in a folder of their own."""
    folder = tmp_path / "model"
    folder.mkdir()
    for path in pinned_model_paths():
        shutil.copyfile(path, folder / path.name)
    return folder


class TestPinnedModelSource:
    def test_a_folder_serves_the_pinned_files(self, tmp_path):
        folder = _model_folder(tmp_path)
        assert pinned_model_files(folder) == pinned_model_files()

    def test_the_environment_names_a_folder(self, tmp_path, monkeypatch):
        folder = _model_folder(tmp_path)
        monkeypatch.setenv(SOURCE_ENV, str(folder))
        monkeypatch.setenv("OVERTURE_TRANSPORTATION_MATCHER_CACHE", str(tmp_path / "x"))
        assert pinned_model_files()[1]["features"] == list(MODEL_FEATURE_NAMES)
        assert not (tmp_path / "x").exists()

    def test_another_file_is_refused(self, tmp_path):
        folder = _model_folder(tmp_path)
        (folder / MODEL_FILE).write_bytes(b"{}")
        with pytest.raises(ValueError, match="SHA-256 differs"):
            pinned_model_files(folder)

    def test_only_https_is_downloaded(self):
        with pytest.raises(ValueError, match="HTTPS"):
            pinned_model_files("http://example.org/models")

    def test_a_download_is_checked_before_it_is_kept(self, tmp_path, monkeypatch):
        import io

        from overture_transportation_matcher import model as module

        monkeypatch.setenv("OVERTURE_TRANSPORTATION_MATCHER_CACHE", str(tmp_path))
        monkeypatch.setattr(module, "urlopen", lambda *_, **__: io.BytesIO(b"other"))
        with pytest.raises(ValueError, match="SHA-256 differs"):
            pinned_model_files("https://example.org/models")
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]


_SCORE_EXAMPLES = """
import json, sys
import numpy as np, pandas as pd, shapely
sys.path.insert(0, sys.argv[1])
import overture_transportation_matcher
from overture_transportation_matcher.model import MatchModel
from overture_transportation_matcher.scoring import pair_features, score_pairs
examples = json.loads(open(sys.argv[2], encoding="utf-8").read())
pairs = pd.DataFrame([e["input"] for e in examples], dtype=object)
for column in ("geometry", "base_geometry"):
    pairs[column] = pd.Series(list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object)
model = MatchModel.load(open(sys.argv[3], "rb").read(), json.loads(open(sys.argv[4]).read()))
scored = score_pairs(pairs, model)
np.save(sys.argv[5], np.hstack([pair_features(pairs).model_matrix, scored[["probability"]]]))
print(overture_transportation_matcher.__file__)
"""


def _read_only_home(tmp_path: Path) -> dict[str, str]:
    """An environment without NUMBA_* or the cache opt-in, whose home can't be written."""
    home = tmp_path / "home"
    home.mkdir(parents=True)
    home.chmod(0o500)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NUMBA_")
        and k != "OVERTURE_TRANSPORTATION_MATCHER_NUMBA_CACHE"
    }
    return {**env, "HOME": str(home), "XDG_CACHE_HOME": str(home / ".cache")}


needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permissions, not root",
)


def _score_examples(package: Path, env: dict[str, str], out: Path) -> np.ndarray:
    model = out.parent / "model"
    if not model.exists():
        model = _model_folder(out.parent)
    args = [
        str(package),
        str(ENGINE / "examples" / "scored_pairs.json"),
        str(model / "spark_model.json"),
        str(model / "spark_manifest.json"),
        str(out),
    ]
    result = subprocess.run(
        [sys.executable, "-c", _SCORE_EXAMPLES, *args],
        env=env,
        cwd=out.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith(str(package)), result.stdout
    return np.load(out)


def _read_only_copy(tmp_path: Path) -> Path:
    installed = tmp_path / "site"
    shutil.copytree(
        ENGINE / "overture_transportation_matcher",
        installed / "overture_transportation_matcher",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for folder in (installed / "overture_transportation_matcher", installed):
        folder.chmod(0o500)
    return installed


@needs_permissions
def test_scores_without_any_writable_cache_and_the_cache_changes_nothing(tmp_path):
    """The platform has no writable compile cache: the engine must run, cache or not."""
    installed = _read_only_copy(tmp_path)
    env = _read_only_home(tmp_path)
    off = _score_examples(installed, env, tmp_path / "off.npy")
    # Opting in where nothing is writable warns and compiles in memory.
    unwritable = _score_examples(
        installed,
        {**env, "OVERTURE_TRANSPORTATION_MATCHER_NUMBA_CACHE": "1"},
        tmp_path / "unwritable.npy",
    )
    cached_env = {
        **env,
        "OVERTURE_TRANSPORTATION_MATCHER_NUMBA_CACHE": "1",
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    first = _score_examples(installed, cached_env, tmp_path / "first.npy")
    assert any((tmp_path / "numba").rglob("*.nbi")), "the opt-in wrote no cache"
    from_cache = _score_examples(installed, cached_env, tmp_path / "from_cache.npy")
    for other in (unwritable, first, from_cache):
        assert off.tobytes() == other.tobytes()
    assert not np.isnan(off[:, -1]).all()


@needs_permissions
def test_runs_from_a_zip_with_the_cache_off(tmp_path):
    """Spark's addPyFile ships a zip; with the cache off nothing needs to be written."""
    archive = tmp_path / "engine.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in sorted((ENGINE / "overture_transportation_matcher").glob("*.py")):
            zipped.write(path, f"overture_transportation_matcher/{path.name}")
    unpacked = _score_examples(
        _read_only_copy(tmp_path), _read_only_home(tmp_path), tmp_path / "a.npy"
    )
    env = {
        **_read_only_home(tmp_path / "zip"),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    zipped = _score_examples(archive, env, tmp_path / "zip.npy")
    assert unpacked.tobytes() == zipped.tobytes()
    assert not (tmp_path / "numba").exists()


def test_the_cache_is_off_unless_asked_for(monkeypatch):
    from overture_transportation_matcher import _jit

    for value, expected in (("", False), ("0", False), ("1", True), ("true", True)):
        monkeypatch.setenv(_jit.CACHE_ENV, value)
        assert _jit.cache_requested() is expected
    monkeypatch.delenv(_jit.CACHE_ENV)
    assert _jit.cache_requested() is False


def test_every_compiled_function_uses_the_engines_decorator():
    for path in MODULES:
        if path.stem == "_jit":
            continue
        text = path.read_text()
        assert "from numba" not in text and "import numba" not in text, path.name
        assert "cache=True" not in text, path.name


def test_the_engine_uses_no_private_spark_api():
    """``_jdf``, ``_jvm`` and ``_jsc`` reach into classic PySpark's JVM objects, which Spark
    Connect (Databricks serverless and shared clusters) doesn't have.

    The one exception is ``_spark_fallback.py``: pick_links_by_tile's grouping for Sedona
    1.7 and 1.8, whose jars lack GraphFrames 0.11. It runs on classic PySpark only and goes
    away once the platform moves to Sedona 1.9.
    """
    allowed = {ENGINE / "overture_transportation_matcher" / "_spark_fallback.py"}
    # What ships: the package, its examples and scripts, the README and pyproject. The tests
    # may use these names, and a virtual environment in this folder has them throughout.
    shipped = [ENGINE / "README.md", ENGINE / "pyproject.toml"]
    for folder in ("overture_transportation_matcher", "examples", "scripts"):
        shipped += (ENGINE / folder).rglob("*")
    for path in shipped:
        if (
            path.is_file()
            and path.suffix in {".py", ".md", ".toml"}
            and path not in allowed
        ):
            text = path.read_text(encoding="utf-8")
            for name in ("_jdf", "_jvm", "_jsc"):
                assert name not in text, f"{path.relative_to(ENGINE)} uses {name}"
