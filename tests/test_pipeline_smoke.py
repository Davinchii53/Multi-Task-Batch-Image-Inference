"""Offline unit and smoke tests for dataset setup, priority queue, and fault recovery."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import torch

from src.config import PipelineConfig
from src.dataset import load_batch_with_isolation, prepare_benchmark_dataset
from src.metrics import aggregate_experiment_trials
from src.pipeline import (
    build_mixed_priority_tasks,
    execute_batch_with_oom_fallback,
    load_resnet50,
    run_baseline_sequential,
    run_concurrent_threads,
    run_fault_tolerance_suite,
    run_optimization_ablation,
    run_parallel_multiprocessing,
)


class PipelineSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = Path(self._tmp.name)
        self.cfg = PipelineConfig(
            base_dir=self.base_dir,
            num_valid_images=24,
            baseline_batch_size=8,
            optimized_batch_size=4,
            high_priority_batch_size=2,
            low_priority_batch_size=8,
            oom_stress_size=64,
            oom_stress_batch_size=48,
            prefer_cuda=False,
        )
        self.valid_paths, self.fault_paths = prepare_benchmark_dataset(
            self.cfg, synthetic_if_offline=True
        )
        self.device = torch.device("cpu")
        self.model = load_resnet50(self.device, use_pretrained=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_corrupt_input_isolation_under_lock(self) -> None:
        mixed = [self.valid_paths[0], *self.fault_paths, self.valid_paths[1]]
        error_log = []
        lock = threading.Lock()
        tensor, ok_paths, batch_errs = load_batch_with_isolation(
            mixed, self.cfg.input_size, error_log=error_log, lock=lock
        )
        self.assertIsNotNone(tensor)
        self.assertEqual(tensor.shape[0], 2)
        self.assertEqual(len(ok_paths), 2)
        self.assertEqual(len(batch_errs), 2)
        self.assertEqual(len(error_log), 2)

    def test_oom_halving_recovery(self) -> None:
        cpu_batch = torch.randn(48, 3, 64, 64)
        processed, oom_flag, events = execute_batch_with_oom_fallback(
            model=self.model,
            cpu_tensor=cpu_batch,
            device=self.device,
            use_inference_mode=True,
            use_amp=False,
            enable_oom_fallback=True,
            simulate_oom_above_batch=16,
        )
        self.assertTrue(oom_flag)
        self.assertEqual(processed, 48)
        self.assertGreaterEqual(len(events), 2)

    def test_experiments_1_to_4_end_to_end_cpu(self) -> None:
        r1 = run_baseline_sequential(self.model, self.valid_paths, self.cfg, self.device)
        self.assertEqual(r1.images_processed, 24)

        tasks_2a = build_mixed_priority_tasks(
            self.valid_paths,
            high_prio_bs=self.cfg.high_priority_batch_size,
            low_prio_bs=self.cfg.low_priority_batch_size,
            target_size=self.cfg.input_size,
            high_prio_task_count=3,
        )
        r2a = run_concurrent_threads(self.model, tasks_2a, self.cfg, self.device)
        self.assertEqual(r2a.images_processed, 24)

        r2b = run_parallel_multiprocessing(
            tasks_2a, self.cfg, self.device, use_pretrained=False, use_amp=False
        )
        self.assertEqual(r2b.images_processed, 24)

        r3 = run_optimization_ablation(self.model, self.valid_paths, self.cfg, self.device)
        self.assertEqual(len(r3), 3)
        self.assertTrue(all(x.images_processed == 24 for x in r3))

        r4 = run_fault_tolerance_suite(
            self.model, self.valid_paths, self.fault_paths, self.cfg, self.device
        )
        self.assertEqual(len(r4), 2)
        self.assertTrue(r4[0].error_flag)
        self.assertTrue(r4[0].details["count_matches_valid"])
        self.assertTrue(r4[1].oom_fallback_flag)
        self.assertEqual(r4[1].images_processed, 48)

    def test_fifo_vs_priority_and_multi_trial_aggregation(self) -> None:
        tasks_fifo = build_mixed_priority_tasks(
            self.valid_paths,
            high_prio_bs=self.cfg.high_priority_batch_size,
            low_prio_bs=self.cfg.low_priority_batch_size,
            target_size=self.cfg.input_size,
            high_prio_task_count=3,
        )
        r_fifo = run_concurrent_threads(
            self.model,
            tasks_fifo,
            self.cfg,
            self.device,
            name="Exp 2A-FIFO: Threads (FIFO)",
            use_priority_queue=False,
        )
        self.assertEqual(r_fifo.images_processed, 24)
        self.assertEqual(r_fifo.details["scheduling_policy"], "fifo")

        tasks_prio = build_mixed_priority_tasks(
            self.valid_paths,
            high_prio_bs=self.cfg.high_priority_batch_size,
            low_prio_bs=self.cfg.low_priority_batch_size,
            target_size=self.cfg.input_size,
            high_prio_task_count=3,
        )
        r_prio = run_concurrent_threads(
            self.model,
            tasks_prio,
            self.cfg,
            self.device,
            name="Exp 2A-Prio: Threads (Priority)",
            use_priority_queue=True,
        )
        self.assertEqual(r_prio.images_processed, 24)
        self.assertEqual(r_prio.details["scheduling_policy"], "priority")

        agg = aggregate_experiment_trials([r_fifo, r_prio])
        self.assertEqual(agg.details["num_trials"], 2)
        self.assertEqual(len(agg.details["trials"]), 2)
        self.assertGreaterEqual(agg.details["elapsed_std_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
