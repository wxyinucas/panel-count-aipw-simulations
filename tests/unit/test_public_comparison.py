"""Public replay boundaries: no Monte Carlo sampling, optimization or resampling."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from panel_count_sim.reporting import comparison_paper as paper
from panel_count_sim.simulation.comparison import sampling, storage
from panel_count_sim.simulation.comparison.production import protocol, runner, summary


class PublicReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sampling, "draw", side_effect=AssertionError), \
             patch.object(np.random, "Generator", side_effect=AssertionError):
            cls.design, cls.batches, cls.manifest = protocol.prepare(2)

    def test_design_and_suffix(self):
        m = self.manifest
        self.assertEqual(m["config"]["counts"], [19000, 23000, 146000, 124000])
        self.assertEqual(m["rng"]["master_seeds"]["G3"], 20271213)
        self.assertEqual(m["config"]["bootstrap_seed"], 20271215)
        self.assertEqual(m["bootstrap"]["draws"], 2000)
        tail = self.batches["n800_suffix"]
        self.assertEqual(len(tail), 9000)
        self.assertEqual((tail[0].key.rep, tail[-1].key.rep), (1000, 3999))
        self.assertTrue(all(row.study == "3" for job in tail for row in job.rows))
        shared = next(j for j in self.batches["n800_prefix"] if j.key.design == "D33")
        self.assertEqual({r.study for r in shared.rows}, {"1B", "2", "3"})
        self.assertLess(len(shared.fits), len(shared.rows))
        runner._check_worker(m)
        with self.assertRaises(RuntimeError):
            runner._check_worker(dict(m, implementation={}))
        with self.assertRaises(ValueError):
            protocol.require_approval(m, protocol.request(dict(m, workers=1)))

    def test_bootstrap_blocks_without_random_numbers(self):
        class Sentinel:
            def integers(self, low, high, *, size, dtype):
                assert size == (2, high - low)
                return np.tile(np.arange(low, high, dtype=dtype), (2, 1))
        ids = summary.index_blocks(Sentinel(), 2, 3, 5)
        np.testing.assert_array_equal(ids[3], ids[5][:, :3])
        np.testing.assert_array_equal(ids[5][:, 3:], [[3, 4], [3, 4]])

    def test_no_restart_or_data_on_failed_preflight(self):
        with TemporaryDirectory() as tmp, \
             patch.object(runner.preflight, "evaluate", return_value={"status": "failed"}), \
             patch.object(runner, "ProcessPoolExecutor", side_effect=AssertionError), \
             patch.object(runner.shutil, "disk_usage") as disk:
            disk.return_value.free = 10**10
            out = Path(tmp) / "attempt"
            with self.assertRaisesRegex(ValueError, "population"):
                runner.run(out, self.design, self.batches, self.manifest)
            with self.assertRaises(FileExistsError):
                runner.run(out, self.design, self.batches, self.manifest)
            self.assertEqual([f.name for f in out.iterdir()], ["preflight.json"])

    def test_refuse_missing_inventory(self):
        with TemporaryDirectory() as tmp:
            root = storage.begin(Path(tmp), self.manifest, protocol.request(self.manifest))
            with self.assertRaisesRegex(ValueError, "missing datasets"):
                summary.reconstruct(root, self.design, self.batches, self.manifest)
            with self.assertRaisesRegex(ValueError, "failed fits"):
                paper.validate_pages({"failures": {"missing": 1}})

    def test_reject_foreign_or_modified_summaries(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            path = base / "one" / "summary.json"
            storage.publish(path, {"check": 1})
            entry = dict(root="one", summary="one/summary.json", summary_sha256=paper._sha256(path))
            self.assertEqual(paper.source_file(base, entry, "summary"), path)
            with self.assertRaisesRegex(ValueError, "path"):
                paper.source_file(base, dict(entry, root="two"), "summary")
            with self.assertRaisesRegex(ValueError, "checksum"):
                paper.source_file(base, dict(entry, summary_sha256="invalid"), "summary")

    def test_dry_run_has_no_writes(self):
        import subprocess
        from panel_count_sim.comparison.registry import ROOT
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            result = subprocess.run(
                [str(ROOT / "scripts/reproduce_publication.sh"), "--dry-run",
                 "--output", str(out), "--workers", "1"],
                capture_output=True, text=True, check=True,
            )
            self.assertFalse(out.exists())
            self.assertIn("studies_1B_2_3", result.stdout)
            self.assertIn("render_studies", result.stdout)
