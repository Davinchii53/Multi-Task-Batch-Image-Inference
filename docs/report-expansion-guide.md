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
   - `Exp 1` (`4.2016 s` Trial 1 vs `3.9064 s` Trial 2, `batch=128`, FP32, grad ON; 3-trial mean `4.0679 ± 0.1496 s`).
   - `Exp 2B` Trial 1 (`12.6094 s` cold) vs. Trial 2 (`3.8138 s`) and Trial 3 (`3.7265 s`), and `Exp 4AB` Trial 1 (`0.9278 s`) vs. Trial 2 (`0.6842 s`) and Trial 3 (`0.6981 s`) — clear proof of Linux's OS Page Cache warming up across repeated reads of the 1,200 exported `CIFAR-10` JPEGs.
2. **Virtual Memory ↔ VRAM / PCIe DMA:** Host tensors cross user/kernel boundaries via DMA into driver-allocated VRAM pages managed by PyTorch's caching allocator.
3. **CPU Scheduler ↔ Async CUDA Streams:** CPU workers push non-blocking kernels onto per-thread `torch.cuda.Stream()` objects and only block at `stream.synchronize()`.

### Q2 (35 pts) — Concurrency (`2A-FIFO` vs. `2A-Prio`) vs. Parallelism (`2B`)
- **FIFO vs. Priority Scheduling (`2A-FIFO` vs. `2A-Prio`):**
  - `Exp 2A-FIFO` (2 threads + CUDA streams + `queue.Queue`): **`3.0700 ± 0.4873 s`** (`397.13 img/s`), `HP` avg **`1,784.51 ± 453.11 ms`** vs. `LP` avg **`1,851.81 ± 444.47 ms`** (`nvidia-smi` `1,495.0 MB`).
  - `Exp 2A-Prio` (2 threads + CUDA streams + `queue.PriorityQueue`): **`2.9067 ± 0.1021 s`** (`413.18 img/s`), `HP` avg **`215.11 ± 7.83 ms`** (**−87.9% / 8.3× faster** than FIFO!) vs. `LP` avg **`1,782.38 ± 51.21 ms`** (`HP_FIRST = true`), `nvidia-smi` **`1,579.0 MB`**.
- **Threads vs. Spawned Processes (`2A-Prio` vs. `2B`):**
  - `Exp 2B` (2 `spawn` processes): **`6.7166 ± 5.1035 s`** (`243.95 img/s`) — **2.31× slower** overall — plus **`4.5065 s`** process spawn & CUDA init overhead (`spawn_startup_sec`), and `HP` avg **`500.91 ± 6.88 ms`** (still 2.33× slower than `2A-Prio`).
  - PyTorch's per-process `peak_allocated_mb` in `2B` looked smaller (`487.92 MB`), while `nvidia-smi` revealed **`2,131.0 MB`** (**+552 MB / +35.0%** above `2A-Prio`'s `1,579.0 MB`) due to two separate CUDA contexts and duplicated `ResNet-50` weights on one `Tesla T4`.

### Q3 (15 pts) — Optimization Ablation Linked to OS Theory
- **Stage 1 (`FP32 + Grad`, `batch=128`):** `3.9811 ± 0.0924 s` | `10,696.15 MB` alloc | `10,952.0 MB` res | `11,131.0 MB` `nvidia-smi` — autograd graph retention bloats the working set (~74% of the `14.56 GiB` T4).
- **Stage 2 (`+ torch.inference_mode()`, `batch=128`):** `3.9756 ± 0.1233 s` | **`1,546.17 MB`** alloc (**−85.5%**) | `2,476.0 MB` res | `2,655.0 MB` `nvidia-smi` — drops dead backward-pass activation pages, shrinking process **working set size**.
- **Stage 3 (`+ torch.amp.autocast('cuda')` FP16 + `batch=64` + `torch.cuda.empty_cache()`):** **`3.3554 ± 0.0102 s`** (`357.64 img/s`, **+18.6% faster**) | **`579.17 MB`** alloc (**−94.6%** vs. Stage 1) | `868.0 MB` res | **`1,047.0 MB`** `nvidia-smi` — half-width FP16 improves **L1/L2 cache locality** & memory-bus utilization, while `empty_cache()` returns idle allocator blocks to curb pool fragmentation.

### Q4 (40 pts) — Synchronization & Fault-Isolation Code Walkthrough Map
Annotate short snippets from these exact symbols in your report:
- `InferenceTask` (`src/pipeline.py:27`) — `(priority, seq_id)` tuple ordering inside `queue.PriorityQueue` so `priority=1` preempts `priority=10` with FIFO tie-breaking.
- `run_concurrent_threads` (`src/pipeline.py:350`) — `queue.PriorityQueue`, `threading.Semaphore(max_gpu_workers)` capping VRAM occupancy, `threading.Lock` protecting shared `processed_total`, `completion_records`, and `error_log`, plus per-worker `torch.cuda.Stream()`.
- `NvidiaSmiPeakMonitor` (`src/metrics.py:59`) — background `nvidia-smi` polling capturing cross-process VRAM peaks.
- `load_batch_with_isolation` (`src/dataset.py:129`) — per-image `try/except` isolating `corrupt_empty.jpg` and `corrupt_text.jpg` (`UnidentifiedImageError`) under `Lock` without dropping valid neighbors.
  - **Kaggle proof (`Exp 4AB`, 3 trials):** `256/256` valid images processed (`count_matches_valid: true`, `0.7700 ± 0.1368 s`), `HP_FIRST = true` (`213.73 ± 41.88 ms` vs. `668.69 ± 126.08 ms`), `error_flag = true`.
- `execute_batch_with_oom_fallback` (`src/pipeline.py:95`) — catches `is_oom_error()`, deletes failed tensor refs, calls `gc.collect()` + `torch.cuda.empty_cache()`, halves chunk size iteratively, and falls back to CPU if `batch_size == 1` still overflows.
  - **Kaggle proof (`Exp 4C`, 3 trials):** Real hardware `CUDA out of memory` at `512×512`, `batch=512` (`Tried to allocate 4.00 GiB`, `3.38 GiB` free on `14.56 GiB` T4), recovered via `empty_cache()` + halving `512 → 256`, completing `512/512` images in `7.8871 ± 0.4512 s` (`12,085.0 MB` `nvidia-smi`).

---

## 3. Final Report & Dec 23 Submission Checklist
- [ ] Assign Group 12 member roles in the cover table of [WIP_AoL_Report_Group12.docx](WIP_AoL_Report_Group12.docx) / Google Doc.
- [ ] Rewrite draft sections into Group 12's own prose using the analysis points above.
- [ ] Refresh **Section a) Table of Contents** and verify consistent APA/IEEE formatting in **Section f) Reference**.
- [ ] Commit an executed copy of [AoL_OS_Group12_Pipeline.ipynb](../notebooks/AoL_OS_Group12_Pipeline.ipynb) with visible Kaggle cell outputs alongside [benchmark_results_tesla_t4.json](figures/benchmark_results_tesla_t4.json).
- [ ] Fill out and sign `FM-BINUS-AE-FSM-144 - Declaration Form - 26.10.docx` (Limited AI use: brainstorming, outline, OS theory review, pipeline scaffolding).
- [ ] Verify final Binusmaya bundle (Final Report + Code/Notebook + Signed Declaration Form) is **< 70 MB** before **Wed, 23 Dec 2026, 23:59 UTC+7**.
