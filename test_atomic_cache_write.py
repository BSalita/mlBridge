"""The hand-record cache is replaced in one step: a failed write leaves the old file whole."""

import pathlib
import tempfile
import unittest
from unittest import mock

import polars as pl

from mlBridge import mlBridgeAugmentLib as augment_lib


class AtomicWriteTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = pathlib.Path(tmp.name) / "cache.parquet"
        self.old = pl.DataFrame({"PBN": ["a", "b"], "x": [1, 2]})
        self.new = pl.DataFrame({"PBN": ["a", "b", "c"], "x": [1, 2, 3]})
        augment_lib.write_parquet_atomic(self.old, self.path)

    def test_replaces_the_file_after_reads_and_scans_of_it(self) -> None:
        frame = pl.read_parquet(self.path)
        lazy = pl.scan_parquet(self.path)
        self.assertEqual(lazy.select(pl.len()).collect().item(), 2)
        augment_lib.write_parquet_atomic(self.new, str(self.path))
        self.assertTrue(frame.equals(self.old))
        self.assertTrue(pl.read_parquet(self.path).equals(self.new))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["cache.parquet"])

    def test_a_write_that_dies_half_way_leaves_the_old_file(self) -> None:
        def dies(frame, target, *args, **kwargs):
            pathlib.Path(target).write_bytes(b"PAR1 half a file")
            raise OSError("disk full")

        with mock.patch.object(pl.DataFrame, "write_parquet", dies):
            with self.assertRaises(OSError):
                augment_lib.write_parquet_atomic(self.new, self.path)
            augmenter = augment_lib.DD_SD_Augmenter.__new__(augment_lib.DD_SD_Augmenter)
            augmenter.hrs_cache_df, augmenter.cache_file_path = self.new, self.path
            with self.assertRaises(OSError):
                augmenter._persist_cache("test")
        self.assertTrue(pl.read_parquet(self.path).equals(self.old))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["cache.parquet"])


if __name__ == "__main__":
    unittest.main()
