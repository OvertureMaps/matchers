# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation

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
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        training_dir = Path(temp_dir.name)
        self.enterContext(patch.object(snapshot, "TRAINING_DIR", training_dir))
        self.enterContext(
            patch.dict(
                os.environ,
                {snapshot.TABLES_BASE_URL_ENV: "https://example.org/tables"},
            )
        )
        table_names = [
            "auto.parquet",
            "human.parquet",
            "auto_inputs.parquet",
            "human_inputs.parquet",
        ]
        table_manifest = {
            name: {"sha256": hashlib.sha256(name.encode()).hexdigest()}
            for name in table_names
        }
        (training_dir / "tables.json").write_text(
            json.dumps({"tables_version": "abcdef012345", "files": table_manifest})
        )
        self.mock_urlopen = self.enterContext(patch.object(snapshot, "urlopen"))

    def test_fetch_tables_once_and_verify_cached_files(self):
        def download_stub(request, timeout):
            self.assertTrue(request.full_url.startswith("https://example.org/tables/"))
            return io.BytesIO(request.full_url.rsplit("/", 1)[1].encode())

        self.mock_urlopen.side_effect = download_stub
        tables_dir = snapshot.fetch_training_tables()
        self.assertEqual(self.mock_urlopen.call_count, 4)
        self.mock_urlopen.side_effect = AssertionError("Unexpected network request")
        snapshot.fetch_training_tables()
        (tables_dir / "auto.parquet").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.fetch_training_tables()

    def test_invalid_download_never_enters_cache(self):
        self.mock_urlopen.return_value = io.BytesIO(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.fetch_training_tables()
        self.assertFalse(list(snapshot.TRAINING_DIR.rglob("*.parquet")))


class TestPairLabels(unittest.TestCase):
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.training_dir = Path(temp_dir.name)
        self.enterContext(patch.object(snapshot, "TRAINING_DIR", self.training_dir))
        self.enterContext(patch.dict(os.environ, clear=False))
        os.environ.pop(snapshot.LABELS_DIR_ENV, None)
        self.label_csv_bytes = b"gers_id,target_id,label\n"
        labels_manifest = {
            "repository": "example/labels",
            "commit": "a" * 40,
            "path": "labels/roads/pairs",
            "files": {
                "dataset=city/data.csv": {
                    "sha256": hashlib.sha256(self.label_csv_bytes).hexdigest()
                }
            },
        }
        (self.training_dir / "labels.json").write_text(json.dumps(labels_manifest))
        self.mock_urlopen = self.enterContext(patch.object(snapshot, "urlopen"))

    def test_download_the_pinned_commit_once(self):
        self.mock_urlopen.side_effect = lambda request, timeout: io.BytesIO(
            self.label_csv_bytes
        )
        labels_dir = snapshot.fetch_pair_labels()
        self.assertEqual(
            self.mock_urlopen.call_args.args[0].full_url,
            "https://raw.githubusercontent.com/example/labels/"
            + "a" * 40
            + "/labels/roads/pairs/dataset=city/data.csv",
        )
        self.assertEqual(
            (labels_dir / "dataset=city/data.csv").read_bytes(), self.label_csv_bytes
        )
        self.mock_urlopen.side_effect = AssertionError("Unexpected network request")
        snapshot.fetch_pair_labels()

    def test_a_checkout_is_verified_and_never_downloads(self):
        self.mock_urlopen.side_effect = AssertionError("Unexpected network request")
        checkout_dir = self.training_dir / "checkout"
        label_file_path = checkout_dir / "labels/roads/pairs/dataset=city/data.csv"
        label_file_path.parent.mkdir(parents=True)
        label_file_path.write_bytes(self.label_csv_bytes)
        os.environ[snapshot.LABELS_DIR_ENV] = str(checkout_dir)
        self.assertEqual(
            snapshot.fetch_pair_labels(), checkout_dir / "labels/roads/pairs"
        )
        label_file_path.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            snapshot.fetch_pair_labels()
