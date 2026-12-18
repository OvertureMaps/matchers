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
            patch.dict(os.environ, {snapshot.TABLES_ENV: "https://example.org/tables"})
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
            json.dumps({"tables_version": "abcdef012345", "files": files})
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


class TestPairLabels(unittest.TestCase):
    """Labels come from a pinned commit of the labels repository or from a checkout."""

    def setUp(self):
        """Pin one label file in a temporary training folder."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(snapshot, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ, clear=False))
        os.environ.pop(snapshot.LABELS_ENV, None)
        self.content = b"gers_id,target_id,label\n"
        pin = {
            "repository": "example/labels",
            "commit": "a" * 40,
            "path": "labels/roads/pairs",
            "files": {
                "dataset=city/data.csv": {
                    "sha256": hashlib.sha256(self.content).hexdigest()
                }
            },
        }
        (self.root / "labels.json").write_text(json.dumps(pin))
        self.open_url = self.enterContext(patch.object(snapshot, "urlopen"))

    def test_download_the_pinned_commit_once(self):
        """The URL names the commit, and a verified file is reused."""
        self.open_url.side_effect = lambda request, timeout: io.BytesIO(self.content)
        folder = snapshot.pair_labels()
        self.assertEqual(
            self.open_url.call_args.args[0].full_url,
            "https://raw.githubusercontent.com/example/labels/"
            + "a" * 40
            + "/labels/roads/pairs/dataset=city/data.csv",
        )
        self.assertEqual((folder / "dataset=city/data.csv").read_bytes(), self.content)
        self.open_url.side_effect = AssertionError("Unexpected network request")
        snapshot.pair_labels()

    def test_a_checkout_is_verified_and_never_downloads(self):
        """A local checkout must hold the pinned bytes."""
        self.open_url.side_effect = AssertionError("Unexpected network request")
        checkout = self.root / "checkout"
        path = checkout / "labels/roads/pairs/dataset=city/data.csv"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.content)
        os.environ[snapshot.LABELS_ENV] = str(checkout)
        self.assertEqual(snapshot.pair_labels(), checkout / "labels/roads/pairs")
        path.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.pair_labels()
