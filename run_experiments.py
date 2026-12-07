"""CLI runner for Multi-Task Batch Image Inference Pipeline (Experiments 1-4)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import torch

from src.config import PipelineConfig, collect_environment_info
from src.dataset import prepare_benchmark_dataset
from src.metrics import (
    ExperimentResult,
    aggregate_experiment_trials,
    generate_charts,
    save_results_json,
)
from src.pipeline import (
    build_mixed_priority_tasks,
    load_resnet50,
    run_baseline_sequential,
    run_concurrent_threads,
    run_fault_tolerance_suite,
    run_optimization_ablation,
    run_parallel_multiprocessing,
    warmup_model,
)


def print_summary_table(results: List[ExperimentResult]) -> None:
    """Print a compact summary table of benchmark metrics to stdout."""
    header = (
        f"{'Experiment':<38} | {'Imgs':>5} | {'Time(s)':>11} | {'Img/s':>7} | "
        f"{'Alloc(MB)':>9} | {'Res(MB)':>8} | {'SMI(MB)':>8} | {'HP ms':>11} | {'Flags'}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        smi = f"{r.peak_nvidia_smi_mb:.0f}" if r.peak_nvidia_smi_mb is not None else "N/A"
        num_trials = r.details.get("num_trials", 1)
        if num_trials > 1:
            t_std = r.details.get("elapsed_std_sec") or 0.0
            time_str = f"{r.elapsed_sec:.2f}±{t_std:.2f}"
            if r.high_priority_avg_latency_ms is not None:
                hp_std = r.details.get("hp_latency_std_ms") or 0.0
                hp = f"{r.high_priority_avg_latency_ms:.0f}±{hp_std:.0f}"
            else:
                hp = "N/A"
        else:
            time_str = f"{r.elapsed_sec:.3f}"
            hp = f"{r.high_priority_avg_latency_ms:.1f}" if r.high_priority_avg_latency_ms is not None else "N/A"
        flags = []
        if r.error_flag:
            flags.append("ERR_HANDLED")
        if r.oom_fallback_flag:
            flags.append("OOM_RECOVERED")
        if r.high_priority_finished_first is True:
            flags.append("HP_FIRST")
        flag_str = ",".join(flags) if flags else "-"
        print(
            f"{r.name:<38} | {r.images_processed:>5} | {time_str:>11} | "
            f"{r.throughput_img_s:>7.1f} | {r.peak_allocated_mb:>9.1f} | "
            f"{r.peak_reserved_mb:>8.1f} | {smi:>8} | {hp:>11} | {flag_str}"
        )
    print("=" * len(header) + "\n")


def run_suite_once(
    exp: str,
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    fault_paths: Sequence[Path],
    cfg: PipelineConfig,
    device: torch.device,
    use_pretrained: bool,
) -> List[ExperimentResult]:
    """Run one complete pass of the requested experiment groups."""
    results: List[ExperimentResult] = []

    if exp in ("all", "1"):
        print("\n>>> Running Experiment 1: Baseline Sequential...")
        results.append(run_baseline_sequential(model, valid_paths, cfg, device))

    if exp in ("all", "2"):
        print("\n>>> Running Experiment 2A-FIFO: Concurrent Threads (FIFO Queue)...")
        tasks_fifo = build_mixed_priority_tasks(
            valid_paths,
            high_prio_bs=cfg.high_priority_batch_size,
            low_prio_bs=cfg.low_priority_batch_size,
            target_size=cfg.input_size,
        )
        results.append(
            run_concurrent_threads(
                model,
                tasks_fifo,
                cfg,
                device,
                name="Exp 2A-FIFO: Threads (FIFO)",
                use_priority_queue=False,
            )
        )

        print("\n>>> Running Experiment 2A-Prio: Concurrent Threads (PriorityQueue)...")
        tasks_prio = build_mixed_priority_tasks(
            valid_paths,
            high_prio_bs=cfg.high_priority_batch_size,
            low_prio_bs=cfg.low_priority_batch_size,
            target_size=cfg.input_size,
        )
        results.append(
            run_concurrent_threads(
                model,
                tasks_prio,
                cfg,
                device,
                name="Exp 2A-Prio: Threads (Priority)",
                use_priority_queue=True,
            )
        )

        print("\n>>> Running Experiment 2B: Parallel Multiprocessing (spawn)...")
        tasks_mp = build_mixed_priority_tasks(
            valid_paths,
            high_prio_bs=cfg.high_priority_batch_size,
            low_prio_bs=cfg.low_priority_batch_size,
            target_size=cfg.input_size,
        )
        results.append(
            run_parallel_multiprocessing(
                tasks_mp, cfg, device, use_pretrained=use_pretrained
            )
        )

    if exp in ("all", "3"):
        print("\n>>> Running Experiment 3: Progressive Optimization Ablation...")
        results.extend(run_optimization_ablation(model, valid_paths, cfg, device))

    if exp in ("all", "4"):
        print("\n>>> Running Experiment 4: Synchronization & Failure Handling...")
        results.extend(
            run_fault_tolerance_suite(model, valid_paths, fault_paths, cfg, device)
        )

    return results


def run_benchmark_suite(
    exp: str,
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    fault_paths: Sequence[Path],
    cfg: PipelineConfig,
    device: torch.device,
    use_pretrained: bool,
    trials: int = 1,
) -> List[ExperimentResult]:
    """Run the benchmark suite across `trials` repetitions and aggregate mean ± std."""
    if trials < 1:
        raise ValueError("--trials must be at least 1")

    all_trials: List[List[ExperimentResult]] = []
    for trial in range(1, trials + 1):
        print(f"\n================ TRIAL {trial}/{trials} ================")
        all_trials.append(
            run_suite_once(exp, model, valid_paths, fault_paths, cfg, device, use_pretrained)
        )

    return [
        aggregate_experiment_trials([trial_runs[i] for trial_runs in all_trials])
        for i in range(len(all_trials[0]))
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Operating Systems AoL Group 12 — Inference Pipeline Benchmarks"
    )
    parser.add_argument(
        "--exp",
        choices=["all", "1", "2", "3", "4"],
        default="all",
        help="Which experiment group to run (default: all)",
    )
    parser.add_argument("--num-valid", type=int, default=1200, help="Valid images to export")
    parser.add_argument("--base-dir", type=Path, default=None, help="Working directory override")
    parser.add_argument("--oom-size", type=int, default=512, help="OOM stress image resolution")
    parser.add_argument("--oom-batch-size", type=int, default=512, help="OOM stress batch size")
    parser.add_argument(
        "--synthetic-offline",
        action="store_true",
        help="Generate synthetic JPEGs instead of downloading CIFAR-10",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip downloading ResNet-50 weights (useful for offline smoke tests)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of repeated trials to average (e.g., 3 on Kaggle)",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials < 1:
        raise ValueError("--trials must be >= 1")

    cfg = PipelineConfig(
        num_valid_images=args.num_valid,
        oom_stress_size=args.oom_size,
        oom_stress_batch_size=args.oom_batch_size,
        prefer_cuda=not args.cpu,
    )
    if args.base_dir is not None:
        cfg.base_dir = args.base_dir

    device = cfg.resolve_device()
    env_info = collect_environment_info(device)
    print("Environment:", env_info)

    valid_paths, fault_paths = prepare_benchmark_dataset(
        cfg, synthetic_if_offline=args.synthetic_offline
    )
    print(f"Dataset ready: {len(valid_paths)} valid images, {len(fault_paths)} fault files.")

    use_pretrained = not args.no_pretrained
    model = load_resnet50(device, use_pretrained=use_pretrained)
    warmup_model(model, device, input_size=cfg.input_size)

    results = run_benchmark_suite(
        args.exp,
        model,
        valid_paths,
        fault_paths,
        cfg,
        device,
        use_pretrained=use_pretrained,
        trials=args.trials,
    )

    print_summary_table(results)
    json_path = save_results_json(results, env_info, cfg.output_dir, trials=args.trials)
    charts = generate_charts(results, cfg.output_dir)
    print(f"Saved JSON metrics: {json_path}")
    for c in charts:
        print(f"Saved chart: {c}")


if __name__ == "__main__":
    main()
