# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Check pinned training downloads and offline reuse without contacting the archive."""

import hashlib
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import snapshot


class TestTrainingTables(unittest.TestCase):
    """Exercise the cache as seen by the trainer and the feature refresh."""

    def setUp(self):
        """Use a small inventory and a temporary cache for every test."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.enterContext(patch.object(snapshot, "ROOT", root))
        self.enterContext(
            patch.dict(
                os.environ, {"CROSSWALK_TRAINING_BASE": "https://example.org/tables"}
            )
        )
        names = [
            "auto.parquet",
            "human.parquet",
            "auto_inputs.parquet",
            "human_inputs.parquet",
        ]
        files = {
            name: {"sha256": hashlib.sha256(name.encode()).hexdigest()}
            for name in names
        }
        (root / "tables.json").write_text(
            json.dumps({"model_version": "abcdef012345", "files": files})
        )
        self.open_url = self.enterContext(patch.object(snapshot, "urlopen"))

    def test_fetch_only_required_tables_and_verify_cached_files(self):
        """Training needs two tables and feature refresh needs the other two."""

        def download(request, timeout):
            self.assertTrue(request.full_url.startswith("https://example.org/tables/"))
            return io.BytesIO(request.full_url.rsplit("/", 1)[1].encode())

        self.open_url.side_effect = download
        cache = snapshot.training_tables()
        self.assertEqual(
            {f.name for f in cache.iterdir()}, {"auto.parquet", "human.parquet"}
        )
        snapshot.training_tables(include_inputs=True)
        self.assertEqual(self.open_url.call_count, 4)
        self.open_url.side_effect = AssertionError("Unexpected network request")
        snapshot.training_tables(include_inputs=True)
        (cache / "auto.parquet").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.training_tables()

    def test_invalid_download_never_enters_cache(self):
        """A truncated file cannot survive as a successful download."""
        self.open_url.return_value = io.BytesIO(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.training_tables()
        self.assertFalse(list(snapshot.ROOT.rglob("*.parquet")))
