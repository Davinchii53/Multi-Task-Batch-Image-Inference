"""Core inference pipeline and Experiments 1-4 implementations."""

from __future__ import annotations

import gc
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.multiprocessing as mp

from .config import PipelineConfig
from .dataset import load_batch_with_isolation
from .metrics import (
    ExperimentResult,
    NvidiaSmiPeakMonitor,
    read_cuda_peak_mb,
    reset_cuda_peak_stats,
)


@dataclass(order=True)
class InferenceTask:
    """Unit of work ordered by (priority, seq_id) inside PriorityQueue."""

    priority: int
    seq_id: int
    task_id: str = field(compare=False)
    image_paths: List[Path] = field(compare=False)
    target_size: int = field(compare=False)
    enqueue_time: float = field(default_factory=time.perf_counter, compare=False)


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA out-of-memory errors across PyTorch 1.x/2.x exception types."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def load_resnet50(device: torch.device, use_pretrained: bool = True) -> torch.nn.Module:
    """Load ResNet-50 in eval mode on the target device."""
    try:
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.DEFAULT if use_pretrained else None
        model = resnet50(weights=weights)
    except ImportError:
        if use_pretrained:
            raise
        # Offline smoke-test fallback when torchvision is not installed locally.
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(16, 1000),
        )
    model.eval()
    model.to(device)
    return model


def warmup_model(model: torch.nn.Module, device: torch.device, input_size: int = 224) -> None:
    """Warm up cuDNN kernel selection before timing benchmarks."""
    dummy = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.inference_mode():
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _forward_tensor(
    model: torch.nn.Module,
    batch_tensor: torch.Tensor,
    device: torch.device,
    use_inference_mode: bool,
    use_amp: bool,
) -> torch.Tensor:
    """Run one forward pass with configurable autograd and AMP precision."""
    amp_enabled = use_amp and device.type == "cuda"
    if use_inference_mode:
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=amp_enabled):
            return model(batch_tensor)
    with torch.amp.autocast("cuda", enabled=amp_enabled):
        return model(batch_tensor)


def execute_batch_with_oom_fallback(
    model: torch.nn.Module,
    cpu_tensor: torch.Tensor,
    device: torch.device,
    use_inference_mode: bool = True,
    use_amp: bool = True,
    enable_oom_fallback: bool = True,
    simulate_oom_above_batch: Optional[int] = None,
) -> Tuple[int, bool, List[Dict[str, Any]]]:
    """Run inference on a CPU batch tensor, recovering from CUDA OOM by halving.

    Returns (processed_count, oom_fallback_flag, oom_events).
    """
    total = cpu_tensor.shape[0]
    if total == 0:
        return 0, False, []

    if not enable_oom_fallback:
        if simulate_oom_above_batch is not None and total > simulate_oom_above_batch:
            raise RuntimeError(f"Simulated CUDA out of memory at batch_size={total}")
        gpu_tensor = cpu_tensor.to(device, non_blocking=True)
        out = _forward_tensor(model, gpu_tensor, device, use_inference_mode, use_amp)
        processed = out.shape[0]
        del gpu_tensor, out
        return processed, False, []

    oom_fallback_flag = False
    oom_events: List[Dict[str, Any]] = []
    chunk_size = total
    offset = 0
    processed_total = 0

    while offset < total:
        sub_cpu = cpu_tensor[offset : offset + chunk_size]
        cur_bs = sub_cpu.shape[0]
        sub_device_tensor = None
        out = None
        try:
            if simulate_oom_above_batch is not None and cur_bs > simulate_oom_above_batch:
                raise RuntimeError(f"Simulated CUDA out of memory at batch_size={cur_bs}")
            sub_device_tensor = sub_cpu.to(device, non_blocking=True)
            out = _forward_tensor(model, sub_device_tensor, device, use_inference_mode, use_amp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            processed_total += out.shape[0]
            offset += cur_bs
        except BaseException as exc:
            if not is_oom_error(exc):
                raise
            oom_fallback_flag = True
            del sub_device_tensor, out
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if cur_bs > 1:
                next_bs = max(1, cur_bs // 2)
                oom_events.append(
                    {
                        "attempted_batch_size": cur_bs,
                        "action": f"empty_cache + halve batch_size to {next_bs}",
                        "error": str(exc).splitlines()[0],
                    }
                )
                chunk_size = next_bs
            else:
                oom_events.append(
                    {
                        "attempted_batch_size": 1,
                        "action": "fallback to CPU execution",
                        "error": str(exc).splitlines()[0],
                    }
                )
                cpu_model = model.to("cpu")
                with torch.inference_mode():
                    cpu_out = cpu_model(sub_cpu)
                processed_total += cpu_out.shape[0]
                del cpu_out
                model.to(device)
                offset += 1
        else:
            del sub_device_tensor, out

    return processed_total, oom_fallback_flag, oom_events


def _chunk_paths(paths: Sequence[Path], batch_size: int) -> List[List[Path]]:
    return [list(paths[i : i + batch_size]) for i in range(0, len(paths), batch_size)]


def build_mixed_priority_tasks(
    valid_paths: Sequence[Path],
    high_prio_bs: int,
    low_prio_bs: int,
    target_size: int,
    high_prio_task_count: int = 12,
) -> List[InferenceTask]:
    """Create mixed High-Priority (priority=1) and Low-Priority (priority=10) tasks.

    A few background batches are queued first so high-priority tasks arrive under
    active GPU contention and prove priority preemption in PriorityQueue.
    """
    hp_needed = min(len(valid_paths) // 4, high_prio_task_count * high_prio_bs)
    hp_paths = valid_paths[:hp_needed]
    lp_paths = valid_paths[hp_needed:]

    hp_chunks = _chunk_paths(hp_paths, high_prio_bs)
    lp_chunks = _chunk_paths(lp_paths, low_prio_bs)

    tasks: List[InferenceTask] = []
    seq = 0
    now = time.perf_counter()

    # Enqueue 3 background tasks first to create initial GPU queue load,
    # then interleave urgent tasks with remaining background batches.
    lead_bg = lp_chunks[:3]
    rest_bg = lp_chunks[3:]

    for chunk in lead_bg:
        tasks.append(
            InferenceTask(
                priority=10,
                seq_id=seq,
                task_id=f"LP_{seq:03d}",
                image_paths=chunk,
                target_size=target_size,
                enqueue_time=now,
            )
        )
        seq += 1

    max_len = max(len(hp_chunks), len(rest_bg))
    for i in range(max_len):
        if i < len(rest_bg):
            tasks.append(
                InferenceTask(
                    priority=10,
                    seq_id=seq,
                    task_id=f"LP_{seq:03d}",
                    image_paths=rest_bg[i],
                    target_size=target_size,
                    enqueue_time=now,
                )
            )
            seq += 1
        if i < len(hp_chunks):
            tasks.append(
                InferenceTask(
                    priority=1,
                    seq_id=seq,
                    task_id=f"HP_{seq:03d}",
                    image_paths=hp_chunks[i],
                    target_size=target_size,
                    enqueue_time=now,
                )
            )
            seq += 1

    return tasks


def run_single_stage(
    name: str,
    mode: str,
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    config: PipelineConfig,
    device: torch.device,
    batch_size: int,
    use_inference_mode: bool,
    use_amp: bool,
    release_cache: bool,
) -> ExperimentResult:
    """Execute sequential single-thread inference for Exp 1 and Exp 3 stages."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reset_cuda_peak_stats(device)

    processed = 0
    error_log: List[Dict[str, str]] = []
    batches = _chunk_paths(valid_paths, batch_size)

    with NvidiaSmiPeakMonitor(device.index or 0) as smi_mon:
        t0 = time.perf_counter()
        for batch_paths in batches:
            cpu_tensor, _, _ = load_batch_with_isolation(
                batch_paths, config.input_size, error_log=error_log
            )
            if cpu_tensor is None:
                continue
            count, _, _ = execute_batch_with_oom_fallback(
                model=model,
                cpu_tensor=cpu_tensor,
                device=device,
                use_inference_mode=use_inference_mode,
                use_amp=use_amp,
                enable_oom_fallback=False,
            )
            processed += count
            del cpu_tensor
            if release_cache and device.type == "cuda":
                torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

    alloc_mb, res_mb = read_cuda_peak_mb(device)
    if not use_inference_mode:
        # Clear any lingering autograd graph allocations between stages.
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return ExperimentResult(
        name=name,
        mode=mode,
        images_processed=processed,
        elapsed_sec=round(elapsed, 4),
        throughput_img_s=round(processed / max(elapsed, 1e-9), 2),
        peak_allocated_mb=alloc_mb,
        peak_reserved_mb=res_mb,
        peak_nvidia_smi_mb=smi_mon.peak_mb,
        error_flag=len(error_log) > 0,
        details={
            "batch_size": batch_size,
            "inference_mode": use_inference_mode,
            "amp_fp16": use_amp,
            "empty_cache": release_cache,
            "errors": error_log,
        },
    )


def run_baseline_sequential(
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    config: PipelineConfig,
    device: torch.device,
) -> ExperimentResult:
    """Experiment 1: Unoptimized sequential baseline (FP32, grad ON, no cache cleanup)."""
    return run_single_stage(
        name="Exp 1: Baseline Sequential",
        mode="1 thread | FP32 | grad ON",
        model=model,
        valid_paths=valid_paths,
        config=config,
        device=device,
        batch_size=config.baseline_batch_size,
        use_inference_mode=False,
        use_amp=False,
        release_cache=False,
    )


def run_concurrent_threads(
    model: torch.nn.Module,
    tasks: Sequence[InferenceTask],
    config: PipelineConfig,
    device: torch.device,
    name: str = "Exp 2A: Concurrent Threads",
    use_amp: bool = True,
    use_priority_queue: bool = True,
) -> ExperimentResult:
    """Experiment 2A & 4A/4B: Multi-threaded PriorityQueue/FIFO + CUDA Streams + Semaphore + Lock."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reset_cuda_peak_stats(device)

    task_q: Any = queue.PriorityQueue() if use_priority_queue else queue.Queue()
    gpu_semaphore = threading.Semaphore(config.max_gpu_workers)
    state_lock = threading.Lock()

    error_log: List[Dict[str, str]] = []
    completion_records: List[Dict[str, Any]] = []
    processed_total = 0

    base_enqueue = time.perf_counter()
    for t in tasks:
        t.enqueue_time = base_enqueue
        task_q.put(t)
    for w in range(config.num_threads):
        task_q.put(InferenceTask(priority=999999, seq_id=10**9 + w, task_id="STOP", image_paths=[], target_size=config.input_size))

    def worker(worker_idx: int) -> None:
        nonlocal processed_total
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        while True:
            task = task_q.get()
            try:
                if task.task_id == "STOP":
                    return
                cpu_tensor, _, _ = load_batch_with_isolation(
                    task.image_paths,
                    task.target_size,
                    error_log=error_log,
                    lock=state_lock,
                )
                batch_count = 0
                if cpu_tensor is not None:
                    with gpu_semaphore:
                        if stream is not None:
                            with torch.cuda.stream(stream):
                                batch_count, _, _ = execute_batch_with_oom_fallback(
                                    model=model,
                                    cpu_tensor=cpu_tensor,
                                    device=device,
                                    use_inference_mode=True,
                                    use_amp=use_amp,
                                    enable_oom_fallback=True,
                                )
                            stream.synchronize()
                        else:
                            batch_count, _, _ = execute_batch_with_oom_fallback(
                                model=model,
                                cpu_tensor=cpu_tensor,
                                device=device,
                                use_inference_mode=True,
                                use_amp=use_amp,
                                enable_oom_fallback=True,
                            )
                    del cpu_tensor

                done_time = time.perf_counter()
                with state_lock:
                    processed_total += batch_count
                    completion_records.append(
                        {
                            "task_id": task.task_id,
                            "priority": task.priority,
                            "worker": worker_idx,
                            "count": batch_count,
                            "latency_ms": (done_time - task.enqueue_time) * 1000.0,
                            "completed_at": done_time,
                        }
                    )
            finally:
                task_q.task_done()

    threads = [
        threading.Thread(target=worker, args=(i,), name=f"InferThread-{i}")
        for i in range(config.num_threads)
    ]

    with NvidiaSmiPeakMonitor(device.index or 0) as smi_mon:
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

    alloc_mb, res_mb = read_cuda_peak_mb(device)

    hp_lats = [r["latency_ms"] for r in completion_records if r["priority"] == 1]
    lp_lats = [r["latency_ms"] for r in completion_records if r["priority"] == 10]
    hp_max_done = max((r["completed_at"] for r in completion_records if r["priority"] == 1), default=0.0)
    lp_after_lead = [
        r["completed_at"]
        for r in completion_records
        if r["priority"] == 10 and int(r["task_id"].split("_")[1]) >= 3
    ]
    hp_first = bool(hp_lats) and (not lp_after_lead or hp_max_done <= max(lp_after_lead))

    sched_label = "PriorityQueue" if use_priority_queue else "FIFO Queue"
    return ExperimentResult(
        name=name,
        mode=f"{config.num_threads} threads | CUDA Streams | {sched_label}",
        images_processed=processed_total,
        elapsed_sec=round(elapsed, 4),
        throughput_img_s=round(processed_total / max(elapsed, 1e-9), 2),
        peak_allocated_mb=alloc_mb,
        peak_reserved_mb=res_mb,
        peak_nvidia_smi_mb=smi_mon.peak_mb,
        high_priority_avg_latency_ms=round(sum(hp_lats) / len(hp_lats), 2) if hp_lats else None,
        low_priority_avg_latency_ms=round(sum(lp_lats) / len(lp_lats), 2) if lp_lats else None,
        high_priority_finished_first=hp_first,
        error_flag=len(error_log) > 0,
        details={
            "scheduling_policy": "priority" if use_priority_queue else "fifo",
            "hp_task_count": len(hp_lats),
            "lp_task_count": len(lp_lats),
            "errors": error_log,
        },
    )


def _mp_worker_loop(
    worker_idx: int,
    task_queue: Any,
    result_queue: Any,
    ready_queue: Any,
    device_str: str,
    use_pretrained: bool,
    use_amp: bool,
) -> None:
    """Spawned OS process worker: owns isolated Python GIL and CUDA context."""
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = load_resnet50(device, use_pretrained=use_pretrained)
    warmup_model(model, device, input_size=224)
    ready_queue.put(worker_idx)

    while True:
        item = task_queue.get()
        if item is None:
            break
        task_id, priority, raw_paths, target_size, enqueue_time = item
        paths = [Path(p) for p in raw_paths]
        cpu_tensor, _, errors = load_batch_with_isolation(paths, target_size)
        count = 0
        if cpu_tensor is not None:
            count, _, _ = execute_batch_with_oom_fallback(
                model=model,
                cpu_tensor=cpu_tensor,
                device=device,
                use_inference_mode=True,
                use_amp=use_amp,
                enable_oom_fallback=True,
            )
            del cpu_tensor
        done_time = time.perf_counter()
        alloc_mb, res_mb = read_cuda_peak_mb(device)
        result_queue.put(
            {
                "task_id": task_id,
                "priority": priority,
                "worker": worker_idx,
                "count": count,
                "latency_ms": (done_time - enqueue_time) * 1000.0,
                "completed_at": done_time,
                "worker_alloc_mb": alloc_mb,
                "worker_res_mb": res_mb,
                "errors": errors,
            }
        )


def run_parallel_multiprocessing(
    tasks: Sequence[InferenceTask],
    config: PipelineConfig,
    device: torch.device,
    use_pretrained: bool = True,
    use_amp: bool = True,
) -> ExperimentResult:
    """Experiment 2B: Multi-process execution (spawn) across CPU cores on 1 GPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue(maxsize=config.num_processes * 2)
    result_queue = ctx.Queue()
    ready_queue = ctx.Queue()

    pq: "queue.PriorityQueue[InferenceTask]" = queue.PriorityQueue()
    workers = [
        ctx.Process(
            target=_mp_worker_loop,
            args=(i, task_queue, result_queue, ready_queue, str(device), use_pretrained, use_amp),
        )
        for i in range(config.num_processes)
    ]

    spawn_t0 = time.perf_counter()
    for proc in workers:
        proc.start()

    # Wait until every spawned process finishes Python import, CUDA context init, and warmup.
    for _ in range(config.num_processes):
        ready_queue.get()
    spawn_startup_sec = time.perf_counter() - spawn_t0

    base_enqueue = time.perf_counter()
    for t in tasks:
        t.enqueue_time = base_enqueue
        pq.put(t)

    def feed_workers() -> None:
        while not pq.empty():
            task = pq.get()
            task_queue.put(
                (
                    task.task_id,
                    task.priority,
                    [str(p) for p in task.image_paths],
                    task.target_size,
                    task.enqueue_time,
                )
            )
        for _ in range(config.num_processes):
            task_queue.put(None)

    feeder = threading.Thread(target=feed_workers, daemon=True)

    with NvidiaSmiPeakMonitor(device.index or 0) as smi_mon:
        t0 = time.perf_counter()
        feeder.start()
        records: List[Dict[str, Any]] = []
        while len(records) < len(tasks):
            records.append(result_queue.get())
        feeder.join()
        for proc in workers:
            proc.join()
        elapsed = time.perf_counter() - t0

    processed_total = sum(r["count"] for r in records)
    all_errors = [err for r in records for err in r["errors"]]
    max_worker_alloc = max((r["worker_alloc_mb"] for r in records), default=0.0)
    max_worker_res = max((r["worker_res_mb"] for r in records), default=0.0)

    hp_lats = [r["latency_ms"] for r in records if r["priority"] == 1]
    lp_lats = [r["latency_ms"] for r in records if r["priority"] == 10]
    hp_max_done = max((r["completed_at"] for r in records if r["priority"] == 1), default=0.0)
    lp_after_lead = [
        r["completed_at"]
        for r in records
        if r["priority"] == 10 and int(r["task_id"].split("_")[1]) >= 3
    ]
    hp_first = bool(hp_lats) and (not lp_after_lead or hp_max_done <= max(lp_after_lead))

    return ExperimentResult(
        name="Exp 2B: Parallel Processes",
        mode=f"{config.num_processes} processes (spawn) | multi-CUDA context",
        images_processed=processed_total,
        elapsed_sec=round(elapsed, 4),
        throughput_img_s=round(processed_total / max(elapsed, 1e-9), 2),
        peak_allocated_mb=max_worker_alloc,
        peak_reserved_mb=max_worker_res,
        peak_nvidia_smi_mb=smi_mon.peak_mb,
        high_priority_avg_latency_ms=round(sum(hp_lats) / len(hp_lats), 2) if hp_lats else None,
        low_priority_avg_latency_ms=round(sum(lp_lats) / len(lp_lats), 2) if lp_lats else None,
        high_priority_finished_first=hp_first,
        error_flag=len(all_errors) > 0,
        details={
            "note": "nvidia-smi captures combined VRAM of all spawned CUDA contexts",
            "spawn_startup_sec": round(spawn_startup_sec, 4),
            "hp_task_count": len(hp_lats),
            "lp_task_count": len(lp_lats),
            "errors": all_errors,
        },
    )


def run_optimization_ablation(
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    config: PipelineConfig,
    device: torch.device,
) -> List[ExperimentResult]:
    """Experiment 3: Progressive 3-stage resource optimization linked to OS theory."""
    stage1 = run_single_stage(
        name="Exp 3: Stage 1 (FP32 + Grad)",
        mode="FP32 | autograd ON | batch=128",
        model=model,
        valid_paths=valid_paths,
        config=config,
        device=device,
        batch_size=config.baseline_batch_size,
        use_inference_mode=False,
        use_amp=False,
        release_cache=False,
    )
    stage2 = run_single_stage(
        name="Exp 3: Stage 2 (+ inference_mode)",
        mode="FP32 | inference_mode | batch=128",
        model=model,
        valid_paths=valid_paths,
        config=config,
        device=device,
        batch_size=config.baseline_batch_size,
        use_inference_mode=True,
        use_amp=False,
        release_cache=False,
    )
    stage3 = run_single_stage(
        name="Exp 3: Stage 3 (+ FP16 AMP & empty_cache)",
        mode="FP16 AMP | inference_mode | tuned batch=64 | empty_cache",
        model=model,
        valid_paths=valid_paths,
        config=config,
        device=device,
        batch_size=config.optimized_batch_size,
        use_inference_mode=True,
        use_amp=True,
        release_cache=True,
    )
    return [stage1, stage2, stage3]


def run_oom_stress_test(
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    config: PipelineConfig,
    device: torch.device,
    simulate_on_cpu: bool = True,
) -> ExperimentResult:
    """Experiment 4C: Intentionally trigger OOM on oversized high-res batch and recover."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reset_cuda_peak_stats(device)

    stress_count = config.oom_stress_batch_size
    if len(valid_paths) < stress_count:
        repeats = (stress_count // len(valid_paths)) + 1
        stress_paths = (list(valid_paths) * repeats)[:stress_count]
    else:
        stress_paths = list(valid_paths[:stress_count])

    # On CPU-only smoke tests, simulate an OOM threshold at batch_size=32
    # so the batch-halving + empty_cache recovery path is still verified.
    sim_threshold = 32 if (device.type == "cpu" and simulate_on_cpu) else None

    with NvidiaSmiPeakMonitor(device.index or 0) as smi_mon:
        t0 = time.perf_counter()
        cpu_tensor, _, decode_errors = load_batch_with_isolation(
            stress_paths, config.oom_stress_size
        )
        assert cpu_tensor is not None
        processed, oom_flag, oom_events = execute_batch_with_oom_fallback(
            model=model,
            cpu_tensor=cpu_tensor,
            device=device,
            use_inference_mode=True,
            use_amp=True,
            enable_oom_fallback=True,
            simulate_oom_above_batch=sim_threshold,
        )
        del cpu_tensor
        elapsed = time.perf_counter() - t0

    alloc_mb, res_mb = read_cuda_peak_mb(device)

    return ExperimentResult(
        name="Exp 4C: CUDA OOM Fallback",
        mode=f"stress {config.oom_stress_size}x{config.oom_stress_size} batch={stress_count}",
        images_processed=processed,
        elapsed_sec=round(elapsed, 4),
        throughput_img_s=round(processed / max(elapsed, 1e-9), 2),
        peak_allocated_mb=alloc_mb,
        peak_reserved_mb=res_mb,
        peak_nvidia_smi_mb=smi_mon.peak_mb,
        error_flag=len(decode_errors) > 0,
        oom_fallback_flag=oom_flag,
        details={
            "simulated_cpu_oom": sim_threshold is not None,
            "oom_events": oom_events,
        },
    )


def run_fault_tolerance_suite(
    model: torch.nn.Module,
    valid_paths: Sequence[Path],
    fault_paths: Sequence[Path],
    config: PipelineConfig,
    device: torch.device,
) -> List[ExperimentResult]:
    """Experiment 4A/4B (sync + corrupt input) and 4C (CUDA OOM fallback)."""
    # Mix the 2 corrupt files directly into a sample of valid images (4A + 4B).
    sample_valid = list(valid_paths[: min(len(valid_paths), 256)])
    mixed_paths = sample_valid[:20] + list(fault_paths) + sample_valid[20:]
    tasks_4ab = build_mixed_priority_tasks(
        mixed_paths,
        high_prio_bs=config.high_priority_batch_size,
        low_prio_bs=config.low_priority_batch_size,
        target_size=config.input_size,
        high_prio_task_count=6,
    )
    res_4ab = run_concurrent_threads(
        model=model,
        tasks=tasks_4ab,
        config=config,
        device=device,
        name="Exp 4AB: Sync & Corrupt Input",
    )
    res_4ab.details["expected_valid_count"] = len(sample_valid)
    res_4ab.details["count_matches_valid"] = res_4ab.images_processed == len(sample_valid)

    res_4c = run_oom_stress_test(
        model=model,
        valid_paths=valid_paths,
        config=config,
        device=device,
    )
    return [res_4ab, res_4c]
