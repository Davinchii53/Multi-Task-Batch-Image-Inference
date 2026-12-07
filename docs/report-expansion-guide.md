# Report Expansion Guide — Sections c–e & Dec 23 Submission Checklist

> **Limited AI Policy Note:** Use this guide as structured talking points, exact metrics, and code references while writing Group 12's final prose in your own words (`FM-BINUS-AE-FSM-144`).

---

## 1. Section c — Literature / Theoretical Review Expansion Points

- **Processes vs. Threads, Linux CFS, & Python GIL**
  - Contrast isolated process virtual address spaces (`spawn` workers) against shared-memory threads inside one Python process.
  - Explain how Linux's **Completely Fair Scheduler (CFS)** time-slices runnable threads/processes across the 4 CPU cores using virtual runtime (`vruntime`).
  - Clarify why Python's **GIL** serializes pure Python bytecode *without* blocking I/O or GPU concurrency: `PIL` C-extension decoding, VFS `read()` syscalls, and asynchronous CUDA kernel launches release the GIL.

- **Host Virtual Memory & OS Page Cache vs. GPU VRAM**
  - Distinguish OS-managed host RAM (page tables, backing storage, kernel **Page Cache** accelerating repeated `.jpg` reads) from GPU VRAM managed by the NVIDIA kernel driver (no transparent swap-to-disk for inference activations—overflow causes an immediate OOM failure).
  - Explain **PyTorch's caching allocator** vs. driver `cudaMalloc` and differentiate the three VRAM telemetry counters:
    - `torch.cuda.memory_allocated()` → live tensor bytes in use.
    - `torch.cuda.memory_reserved()` → total pool blocks held from the CUDA driver.
    - `nvidia-smi` → total physical GPU memory across *all* OS processes and CUDA contexts.

- **Disk-to-GPU I/O Path & Asynchronous CUDA Streams**
  - Trace the full boundary chain: disk blocks → kernel **Page Cache** (`read()` / `mmap()`) → user-space NumPy/PyTorch CPU tensor → **PCIe DMA** transfer → GPU VRAM (`ioctl()`).
  - Explain asynchronous kernel launches into `torch.cuda.Stream()`: the CPU enqueues work and advances unless `synchronize()` or device-to-host copies force a wait.

- **Concurrency vs. Parallelism on Single-GPU Hardware**
  - **Concurrency:** Overlapping I/O, PCIe transfers, and GPU compute via threads + separate CUDA streams sharing one CUDA context.
  - **Parallelism:** Multi-core CPU decoding via separate `spawn` processes—at the cost of duplicated CUDA contexts in VRAM and hardware time-slicing on a single GPU.

- **Synchronization & Graceful Fault Tolerance**
  - Map critical-section hazards (lost updates on shared counters, torn log writes, VRAM oversubscription) to `queue.PriorityQueue`, `threading.Semaphore`, and `threading.Lock`.
  - Frame per-file decode isolation and `torch.OutOfMemoryError` batch-halving as OS-style **graceful degradation**.

---

## 2. Section d (Weakness) & Section e (Proposed Solution) — Deep Analysis Points

### Q1 (10 pts) — Three OS Interrelationships Checklist
Tie [q1_architecture_diagram.png](figures/q1_architecture_diagram.png) explicitly to all three interrelationships in prose:
1. **I/O Subsystem ↔ CPU Scheduler:** Blocking `.jpg` reads move a thread off the runnable queue until disk/Page Cache bytes arrive; **OS Page Cache** warm-hit proof appears directly in your Kaggle timings:
   - `Exp 1` (`batch=128`, FP32, grad ON): **`4.5427 s`** (`264.16 img/s`) on initial disk pass.
   - `Exp 3 Stage 1` (identical config, run after `Exp 1–2`): **`4.1274 s`** (`290.74 img/s`) — **`0.415 s` faster** because the 1,200 exported `CIFAR-10` JPEGs were warm in Linux's OS Page Cache.
2. **Virtual Memory ↔ VRAM / PCIe DMA:** Host tensors cross user/kernel boundaries via DMA into driver-allocated VRAM pages managed by PyTorch's caching allocator.
3. **CPU Scheduler ↔ Async CUDA Streams:** CPU workers push non-blocking kernels onto per-thread `torch.cuda.Stream()` objects and only block at `stream.synchronize()`.

### Q2 (35 pts) — Concurrency (`2A`) vs. Parallelism (`2B`) Nuance
- **Throughput & Startup Overhead:**
  - `Exp 2A` (2 threads + CUDA streams + `PriorityQueue`): **`3.6356 s`** (`330.07 img/s`), `HP` avg **`856.67 ms`** vs. `LP` avg **`2,482.52 ms`** (`HP_FIRST = true`), `nvidia-smi` peak **`1,403.0 MB`**.
  - `Exp 2B` (2 `spawn` processes): **`9.0876 s`** (`132.05 img/s`) — **2.50× slower** overall — plus **`4.9893 s`** process spawn & CUDA init overhead (`spawn_startup_sec`).
- **Hidden VRAM Penalty Exposed by `nvidia-smi`:**
  - PyTorch's per-process `peak_allocated_mb` in `2B` looked smaller (`487.92 MB`), while `nvidia-smi` revealed **`1,955.0 MB`** (**+552 MB / +39.3%** above `2A`'s `1,403.0 MB`) due to two separate CUDA contexts and duplicated `ResNet-50` weights on one `Tesla T4`.
- **Explaining `2B`'s Lower `HP` Avg Latency (`511.51 ms` vs. `856.67 ms`):**
  - Do not gloss over this in your report. In `2A`, threads queued all 30 tasks rapidly into GPU streams so early `HP` tasks overlapped with a fuller GPU burst (`3.64 s` total). In `2B`, the bounded `ctx.Queue(maxsize=4)` (`num_processes * 2`) throttled IPC dispatch, leaving fewer `LP` batches queued inside the GPU ahead of early `HP` pops—even though IPC pickling and single-GPU context switching made total completion **2.50× slower**.

### Q3 (15 pts) — Optimization Ablation Linked to OS Theory
- **Stage 1 (`FP32 + Grad`, `batch=128`):** `4.1274 s` | `10,623.15 MB` alloc | `10,776.0 MB` res | `10,955.0 MB` `nvidia-smi` — autograd graph retention bloats the working set (~73% of the `14.56 GiB` T4).
- **Stage 2 (`+ torch.inference_mode()`, `batch=128`):** `4.1011 s` | **`1,473.17 MB`** alloc (**−86.1%**) | `2,300.0 MB` res | `2,479.0 MB` `nvidia-smi` — drops dead backward-pass activation pages, shrinking process **working set size**.
- **Stage 3 (`+ torch.amp.autocast('cuda')` FP16 + `batch=64` + `torch.cuda.empty_cache()`):** **`3.6163 s`** (`331.83 img/s`, **+14.1% faster**) | **`506.17 MB`** alloc (**−95.2%** vs. Stage 1) | `692.0 MB` res | **`871.0 MB`** `nvidia-smi` — half-width FP16 improves **L1/L2 cache locality** & memory-bus utilization, while `empty_cache()` returns idle allocator blocks to curb pool fragmentation.

### Q4 (40 pts) — Synchronization & Fault-Isolation Code Walkthrough Map
Annotate short snippets from these exact symbols in your report:
- `InferenceTask` (`src/pipeline.py:27`) — `(priority, seq_id)` tuple ordering inside `queue.PriorityQueue` so `priority=1` preempts `priority=10` with FIFO tie-breaking.
- `run_concurrent_threads` (`src/pipeline.py:350`) — `queue.PriorityQueue`, `threading.Semaphore(max_gpu_workers)` capping VRAM occupancy, `threading.Lock` protecting shared `processed_total`, `completion_records`, and `error_log`, plus per-worker `torch.cuda.Stream()`.
- `NvidiaSmiPeakMonitor` (`src/metrics.py:59`) — background `nvidia-smi` polling capturing cross-process VRAM peaks.
- `load_batch_with_isolation` (`src/dataset.py:129`) — per-image `try/except` isolating `corrupt_empty.jpg` and `corrupt_text.jpg` (`UnidentifiedImageError`) under `Lock` without dropping valid neighbors.
  - **Kaggle proof (`Exp 4AB`):** `256/256` valid images processed (`count_matches_valid: true`, `1.1403 s`), `HP_FIRST = true` (`284.83 ms` vs. `961.16 ms`), `error_flag = true`.
- `execute_batch_with_oom_fallback` (`src/pipeline.py:95`) — catches `is_oom_error()`, deletes failed tensor refs, calls `gc.collect()` + `torch.cuda.empty_cache()`, halves chunk size iteratively, and falls back to CPU if `batch_size == 1` still overflows.
  - **Kaggle proof (`Exp 4C`):** Real hardware `CUDA out of memory` at `512×512`, `batch=512` (`Tried to allocate 4.00 GiB`, `3.68 GiB` free on `14.56 GiB` T4), recovered via `empty_cache()` + halving `512 → 256`, completing `512/512` images in `8.0575 s` (`11,909.0 MB` `nvidia-smi`).

---

## 3. Final Report & Dec 23 Submission Checklist
- [ ] Assign Group 12 member roles in the cover table of [WIP_AoL_Report_Group12.docx](WIP_AoL_Report_Group12.docx) / Google Doc.
- [ ] Rewrite draft sections into Group 12's own prose using the analysis points above.
- [ ] Refresh **Section a) Table of Contents** and verify consistent APA/IEEE formatting in **Section f) Reference**.
- [ ] Commit an executed copy of [AoL_OS_Group12_Pipeline.ipynb](../notebooks/AoL_OS_Group12_Pipeline.ipynb) with visible Kaggle cell outputs alongside [benchmark_results_tesla_t4.json](figures/benchmark_results_tesla_t4.json).
- [ ] Fill out and sign `FM-BINUS-AE-FSM-144 - Declaration Form - 26.10.docx` (Limited AI use: brainstorming, outline, OS theory review, pipeline scaffolding).
- [ ] Verify final Binusmaya bundle (Final Report + Code/Notebook + Signed Declaration Form) is **< 70 MB** before **Wed, 23 Dec 2026, 23:59 UTC+7**.
