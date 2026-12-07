"""VRAM telemetry, nvidia-smi peak sampling, latency tracking, and chart generation."""

from __future__ import annotations

import json
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


@dataclass
class ExperimentResult:
    """Normalized benchmark output across Experiments 1-4."""

    name: str
    mode: str
    images_processed: int
    elapsed_sec: float
    throughput_img_s: float
    peak_allocated_mb: float = 0.0
    peak_reserved_mb: float = 0.0
    peak_nvidia_smi_mb: Optional[float] = None
    high_priority_avg_latency_ms: Optional[float] = None
    low_priority_avg_latency_ms: Optional[float] = None
    high_priority_finished_first: Optional[bool] = None
    error_flag: bool = False
    oom_fallback_flag: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


def query_nvidia_smi_vram_mb(device_index: int = 0) -> Optional[float]:
    """Query total device VRAM currently in use across all OS processes via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        line = out.strip().splitlines()[0].strip()
        return float(line)
    except Exception:  # noqa: BLE001 — CPU-only environments lack nvidia-smi
        return None


class NvidiaSmiPeakMonitor:
    """Background sampler tracking peak total GPU VRAM across multi-process runs."""

    def __init__(self, device_index: int = 0, interval_sec: float = 0.05) -> None:
        self.device_index = device_index
        self.interval_sec = interval_sec
        self.peak_mb: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            val = query_nvidia_smi_vram_mb(self.device_index)
            if val is not None:
                if self.peak_mb is None or val > self.peak_mb:
                    self.peak_mb = val
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "NvidiaSmiPeakMonitor":
        initial = query_nvidia_smi_vram_mb(self.device_index)
        self.peak_mb = initial
        if initial is not None:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def reset_cuda_peak_stats(device: torch.device) -> None:
    """Synchronize and clear PyTorch peak memory counters before a benchmark."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def read_cuda_peak_mb(device: torch.device) -> Tuple[float, float]:
    """Return (peak_allocated_mb, peak_reserved_mb) for the current process."""
    if device.type != "cuda":
        return 0.0, 0.0
    torch.cuda.synchronize(device)
    alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    res_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
    return round(alloc_mb, 2), round(res_mb, 2)


def _mean_and_std(values: List[float], decimals: int = 4) -> Tuple[float, float]:
    """Compute rounded sample mean and standard deviation across repeated trials."""
    avg = round(statistics.mean(values), decimals)
    std = round(statistics.stdev(values), decimals) if len(values) > 1 else 0.0
    return avg, std


def aggregate_experiment_trials(runs: List[ExperimentResult]) -> ExperimentResult:
    """Aggregate 1 or more trial results for the same experiment into mean ± std."""
    if not runs:
        raise ValueError("aggregate_experiment_trials requires at least one ExperimentResult")
    if len(runs) == 1:
        single = runs[0]
        single.details.setdefault("num_trials", 1)
        return single

    elapsed_avg, elapsed_std = _mean_and_std([r.elapsed_sec for r in runs], decimals=4)
    tput_avg, tput_std = _mean_and_std([r.throughput_img_s for r in runs], decimals=2)
    alloc_avg, alloc_std = _mean_and_std([r.peak_allocated_mb for r in runs], decimals=2)
    res_avg, res_std = _mean_and_std([r.peak_reserved_mb for r in runs], decimals=2)

    smi_vals = [r.peak_nvidia_smi_mb for r in runs if r.peak_nvidia_smi_mb is not None]
    if smi_vals:
        smi_avg_val, smi_std_val = _mean_and_std(smi_vals, decimals=2)
        smi_avg: Optional[float] = smi_avg_val
        smi_std: Optional[float] = smi_std_val
    else:
        smi_avg, smi_std = None, None

    hp_vals = [r.high_priority_avg_latency_ms for r in runs if r.high_priority_avg_latency_ms is not None]
    if hp_vals:
        hp_avg_val, hp_std_val = _mean_and_std(hp_vals, decimals=2)
        hp_avg: Optional[float] = hp_avg_val
        hp_std: Optional[float] = hp_std_val
    else:
        hp_avg, hp_std = None, None

    lp_vals = [r.low_priority_avg_latency_ms for r in runs if r.low_priority_avg_latency_ms is not None]
    if lp_vals:
        lp_avg_val, lp_std_val = _mean_and_std(lp_vals, decimals=2)
        lp_avg: Optional[float] = lp_avg_val
        lp_std: Optional[float] = lp_std_val
    else:
        lp_avg, lp_std = None, None

    hp_first: Optional[bool]
    if all(r.high_priority_finished_first is not None for r in runs):
        hp_first = all(bool(r.high_priority_finished_first) for r in runs)
    else:
        hp_first = None

    details = dict(runs[-1].details)
    details.update(
        {
            "num_trials": len(runs),
            "elapsed_std_sec": elapsed_std,
            "throughput_std_img_s": tput_std,
            "peak_allocated_std_mb": alloc_std,
            "peak_reserved_std_mb": res_std,
            "peak_nvidia_smi_std_mb": smi_std,
            "hp_latency_std_ms": hp_std,
            "lp_latency_std_ms": lp_std,
            "trials": [
                {
                    "trial": idx + 1,
                    "elapsed_sec": r.elapsed_sec,
                    "throughput_img_s": r.throughput_img_s,
                    "peak_allocated_mb": r.peak_allocated_mb,
                    "peak_reserved_mb": r.peak_reserved_mb,
                    "peak_nvidia_smi_mb": r.peak_nvidia_smi_mb,
                    "high_priority_avg_latency_ms": r.high_priority_avg_latency_ms,
                    "low_priority_avg_latency_ms": r.low_priority_avg_latency_ms,
                    "high_priority_finished_first": r.high_priority_finished_first,
                }
                for idx, r in enumerate(runs)
            ],
        }
    )

    return ExperimentResult(
        name=runs[-1].name,
        mode=runs[-1].mode,
        images_processed=runs[-1].images_processed,
        elapsed_sec=elapsed_avg,
        throughput_img_s=tput_avg,
        peak_allocated_mb=alloc_avg,
        peak_reserved_mb=res_avg,
        peak_nvidia_smi_mb=smi_avg,
        high_priority_avg_latency_ms=hp_avg,
        low_priority_avg_latency_ms=lp_avg,
        high_priority_finished_first=hp_first,
        error_flag=any(r.error_flag for r in runs),
        oom_fallback_flag=any(r.oom_fallback_flag for r in runs),
        details=details,
    )


def save_results_json(
    results: List[ExperimentResult],
    env_info: Dict[str, Any],
    output_dir: Path,
    trials: int = 1,
) -> Path:
    """Persist structured benchmark metrics and environment info to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "benchmark_results.json"
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trials": trials,
        "environment": env_info,
        "experiments": [asdict(r) for r in results],
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def generate_charts(results: List[ExperimentResult], output_dir: Path) -> List[Path]:
    """Create comparison plots for Experiment 2 and Experiment 3 if present."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    exp2 = [r for r in results if r.name.startswith("Exp 2")]
    if len(exp2) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
        labels = [r.name.replace("Exp ", "").replace(": ", "\n") for r in exp2]
        times = [r.elapsed_sec for r in exp2]
        time_errs = [float(r.details.get("elapsed_std_sec") or 0.0) for r in exp2]
        hp_lat = [r.high_priority_avg_latency_ms or 0.0 for r in exp2]
        hp_errs = [float(r.details.get("hp_latency_std_ms") or 0.0) for r in exp2]
        vram = [
            r.peak_nvidia_smi_mb if r.peak_nvidia_smi_mb is not None else r.peak_allocated_mb
            for r in exp2
        ]

        time_kw = {"yerr": time_errs, "capsize": 4} if any(time_errs) else {}
        hp_kw = {"yerr": hp_errs, "capsize": 4} if any(hp_errs) else {}

        axes[0].bar(labels, times, color=["#64748B", "#1E3A5F", "#0F766E"][: len(exp2)], **time_kw)
        axes[0].set_title("Total Execution Time (s)")
        axes[0].set_ylabel("Seconds (lower is better)")

        axes[1].bar(labels, hp_lat, color=["#64748B", "#2563EB", "#D97706"][: len(exp2)], **hp_kw)
        axes[1].set_title("High-Priority Avg Latency (ms)")
        axes[1].set_ylabel("Milliseconds")

        axes[2].bar(labels, vram, color=["#64748B", "#334155", "#B91C1C"][: len(exp2)])
        axes[2].set_title("Peak GPU VRAM (MB)")
        axes[2].set_ylabel("MB (nvidia-smi / alloc)")

        for ax in axes:
            ax.tick_params(axis="x", rotation=10)
            ax.grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle("Experiment 2: FIFO vs. Priority Threads vs. Parallel Processes", fontweight="bold")
        fig.tight_layout()
        chart2 = output_dir / "exp2_concurrency_vs_parallelism.png"
        fig.savefig(chart2, dpi=160)
        plt.close(fig)
        created.append(chart2)

    exp3 = [r for r in results if r.name.startswith("Exp 3")]
    if len(exp3) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        labels = [r.name.replace("Exp 3: ", "") for r in exp3]
        alloc = [r.peak_allocated_mb for r in exp3]
        res = [r.peak_reserved_mb for r in exp3]
        times = [r.elapsed_sec for r in exp3]
        time_errs = [float(r.details.get("elapsed_std_sec") or 0.0) for r in exp3]
        time_kw = {"yerr": time_errs, "capsize": 4} if any(time_errs) else {}

        x = range(len(labels))
        width = 0.35
        axes[0].bar([i - width / 2 for i in x], alloc, width=width, label="Peak Allocated", color="#1E3A5F")
        axes[0].bar([i + width / 2 for i in x], res, width=width, label="Peak Reserved", color="#64748B")
        axes[0].set_xticks(list(x))
        axes[0].set_xticklabels(labels, rotation=12)
        axes[0].set_ylabel("VRAM (MB)")
        axes[0].set_title("VRAM Footprint Across Optimization Stages")
        axes[0].legend()
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        axes[1].bar(labels, times, color=["#991B1B", "#D97706", "#15803D"][: len(labels)], **time_kw)
        axes[1].tick_params(axis="x", rotation=12)
        axes[1].set_ylabel("Seconds")
        axes[1].set_title("Execution Time Across Stages")
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle("Experiment 3: Resource Optimization Ablation", fontweight="bold")
        fig.tight_layout()
        chart3 = output_dir / "exp3_optimization_ablation.png"
        fig.savefig(chart3, dpi=160)
        plt.close(fig)
        created.append(chart3)

    return created
