# Multi-Task-Batch-Image-Inference

### Multi-Task Batch Image Inference Pipeline with Priority Scheduling & OOM Fallback

**Sequential · Multithreading (FIFO & Priority) · Multiprocessing · VRAM Optimization · Fault Recovery**

CIFAR-10 / ResNet-50 / PyTorch / Kaggle Tesla T4 (Linux) — Operating Systems (`COMP6716031`) AoL Group 12

[Open Notebook](notebooks/AoL_OS_Group12_Pipeline.ipynb) · [Benchmark JSON](results/benchmark_results_tesla_t4.json) · [All Figures](results/figures)

Does adding threads or worker processes always speed up GPU inference—and how does an Operating System keep urgent tasks responsive, memory bounded, and pipelines alive when files corrupt or VRAM overflows? This Operating Systems Assurance of Learning (AoL) project (`COMP6716031`, Class `LA75 - LEC`, Instructor `D6670 - Budi Juarto S.T., M.Kom.`) tests, measures, optimizes, and protects how Linux manages CPU scheduling, Disk I/O & Page Cache, System RAM, and GPU VRAM during multi-task `ResNet-50` batch inference on a single GPU. Rather than optimizing classification accuracy, the focus is on OS resource behavior, synchronization, and graceful fault recovery.

> **Key Finding:** Priority-scheduled multithreading with CUDA streams (`Exp 2A-Prio`) reduces High-Priority latency by **87.9%** (**8.3× faster** than FIFO: `215.11 ms` vs. `1,784.51 ms`) and runs **2.31× faster** overall than `spawn` multiprocessing while using **552 MB less GPU VRAM** (`1,579.0 MB` vs. `2,131.0 MB`). Enabling `torch.inference_mode()`, FP16 AMP, tuned batching (`batch=64`), and `torch.cuda.empty_cache()` cuts peak allocated VRAM by **94.6%** (`10,696.15 MB` → `579.17 MB`) and improves throughput by **18.6%**. Under fault injection, the pipeline isolates corrupt images (`256/256` valid completed) and recovers automatically from a real hardware `CUDA out of memory` failure via `512 → 256` batch halving.

![Experiment 2: FIFO vs. Priority Threads vs. Parallel Processes](results/figures/exp2_concurrency_vs_parallelism.png)

## Navigation

- [System Architecture](#system-architecture)
- [Experiment Design](#experiment-design)
- [Dataset & Workload](#dataset--workload)
- [Main Results](#main-results)
- [Why Do the Results Differ?](#why-do-the-results-differ)
- [How to Run](#how-to-run)
- [Repository Structure](#repository-structure)
- [Environment & Scope of Interpretation](#environment--scope-of-interpretation)

## System Architecture

Python applications never access storage blocks or GPU hardware directly—every read, allocation, and kernel launch crosses Operating System and driver boundaries across four layers:

1. **Application Layer (User Space):** Enqueues mixed-priority tasks (`High-Priority` vs. `Low-Priority`), runs worker threads or spawned processes, and coordinates shared state using `queue.PriorityQueue`, `threading.Semaphore`, and `threading.Lock`.
2. **Runtime & Framework Layer (User Space Libraries):** PyTorch manages tensor operations, `torch.cuda.Stream()` queues, FP16 `autocast`, and its caching allocator (reusing freed VRAM blocks without calling the CUDA driver on every batch).
3. **Operating System Kernel & Driver Layer:** Linux CFS time-slices threads and processes across CPU cores; VFS & the **OS Page Cache** buffer disk reads in System RAM; the NVIDIA kernel driver maps physical VRAM pages, manages CUDA contexts, and schedules hardware queues.
4. **Hardware Layer:** Multi-core CPU + System RAM transferring tensors over **PCIe DMA** into a single pinned NVIDIA GPU (`cuda:0`).

![4-Layer OS Architecture Diagram](results/figures/q1_architecture_diagram.png)

## Experiment Design

| Component | Design |
| --- | --- |
| Experiment 1 (`Baseline`) | Single thread, sequential loop, FP32, autograd enabled (`grad ON`), `batch_size=128`, no `empty_cache()` |
| Experiment 2A (`FIFO` vs `Priority`) | 2 worker threads in 1 process sharing 1 CUDA context, per-thread `torch.cuda.Stream()`, comparing `queue.Queue` (FIFO) vs. `queue.PriorityQueue` |
| Experiment 2B (`Parallel`) | 2 independent `spawn` processes (`torch.multiprocessing`) with isolated GILs and separate CUDA contexts on `cuda:0` |
| Experiment 3 (`Optimization`) | 3-stage ablation on the same workload: Stage 1 (FP32 + Grad) → Stage 2 (`+ inference_mode`) → Stage 3 (`+ FP16 AMP`, `batch=64`, `empty_cache()`) |
| Experiment 4AB (`Sync & Corrupt`) | Concurrent `PriorityQueue` + `Semaphore` + `Lock` with 2 corrupt files mixed into `256` valid images |
| Experiment 4C (`CUDA OOM`) | Oversized `512×512` batch (`batch_size=512`) triggering real hardware `torch.OutOfMemoryError` and testing automatic `empty_cache()` + batch-halving recovery |
| Metrics | Wall-clock time (`perf_counter`), throughput (`img/s`), HP/LP latency (`ms`), `torch.cuda` peak allocated & reserved MB, and background `nvidia-smi` polling |
| Controls | Identical `1,200`-image valid dataset across Exp 1–3, pinned `cuda:0`, cuDNN warmup before timing, seed `42`, and `3` repeated trials (`mean ± std`) |

The stored telemetry comes from the Kaggle `Tesla T4` run on **`2026-12-07 14:42:06`** across **3 repeated trials** per experiment (`results/benchmark_results_tesla_t4.json`).

## Dataset & Workload

Because this AoL evaluates OS resource scheduling, Disk I/O, VRAM management, and fault tolerance, the pipeline exports images to real files on disk rather than keeping pre-decoded tensors in RAM so that VFS `read()` calls, CPU decoding (`PIL`), and the Linux **OS Page Cache** are genuinely exercised.

| Dataset Part | Contents & Purpose |
| --- | --- |
| Part A — Valid Workload | `1,200` `CIFAR-10` test-split images exported as `.jpg` files and decoded/resized to `224×224` at inference time |
| Part B — Corrupt Input Faults | `corrupt_empty.jpg` (0-byte file) and `corrupt_text.jpg` (plain ASCII text saved with a `.jpg` extension) |
| Part C — CUDA OOM Stress Batch | `512` valid images resized to `512×512` in a single `batch_size=512` submission (~4.00 GiB allocation request on 14.56 GiB VRAM) |

<details>
<summary>View mixed-priority task schedule used in Experiment 2</summary>

`build_mixed_priority_tasks()` constructs **30 tasks** totaling **1,200 images**:
- **Lead Background Load:** `3` Low-Priority tasks (`priority=10`, `batch_size=64`) are enqueued first so workers are busy under GPU contention.
- **Interleaved Urgent & Background Tasks:** `12` High-Priority tasks (`priority=1`, `batch_size=4`, `48` images) are interleaved with the remaining `15` Low-Priority tasks (`priority=10`, `batch_size=64`, `960` images).

</details>

## Main Results

The table below reports the 3-trial mean (± standard deviation) for every experiment on Kaggle `Tesla T4` (`cuda:0`, `14,911.69 MB` total VRAM):

| Experiment | Images | Time (s) | Throughput | Peak Alloc (MB) | `nvidia-smi` (MB) | HP Avg Latency | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp 1: Baseline Sequential | 1,200 | `4.07 ± 0.15` | `295.26 img/s` | `10,659.65` | `11,027.67` | — | — |
| Exp 2A-FIFO: Threads (FIFO) | 1,200 | `3.07 ± 0.49` | `397.13 img/s` | `799.68` | `1,495.00` | `1,784.51 ± 453.11 ms` | `HP_FIRST` |
| Exp 2A-Prio: Threads (Priority) | 1,200 | **`2.91 ± 0.10`** | **`413.18 img/s`** | `787.69` | `1,579.00` | **`215.11 ± 7.83 ms`** | `HP_FIRST` |
| Exp 2B: Parallel Processes | 1,200 | `6.72 ± 5.10` | `243.95 img/s` | `487.92` *(per worker)* | `2,131.00` | `500.91 ± 6.88 ms` | `HP_FIRST` |
| Exp 3: Stage 1 (FP32 + Grad) | 1,200 | `3.98 ± 0.09` | `301.53 img/s` | `10,696.15` | `11,131.00` | — | — |
| Exp 3: Stage 2 (+ `inference_mode`) | 1,200 | `3.98 ± 0.12` | `302.03 img/s` | `1,546.17` | `2,655.00` | — | — |
| Exp 3: Stage 3 (+ FP16 AMP & `empty_cache`) | 1,200 | **`3.36 ± 0.01`** | **`357.64 img/s`** | **`579.17`** | **`1,047.00`** | — | — |
| Exp 4AB: Sync & Corrupt Input | 256 / 256 | `0.77 ± 0.14` | `338.91 img/s` | `628.97` | `1,623.00` | `213.73 ± 41.88 ms` | `ERR_HANDLED, HP_FIRST` |
| Exp 4C: CUDA OOM Fallback | 512 / 512 | `7.89 ± 0.45` | `65.05 img/s` | `11,736.46` | `12,085.00` | — | `OOM_RECOVERED` |

### Concurrency vs. Parallelism & Priority Scheduling (Exp 2)

Switching from a FIFO queue (`Exp 2A-FIFO`) to `queue.PriorityQueue` (`Exp 2A-Prio`) drops High-Priority average latency from **`1,784.51 ms`** to **`215.11 ms`** (**−87.9% / 8.3× faster**) while boosting total throughput from `397.13` to **`413.18 img/s`**. By contrast, spawning 2 OS processes (`Exp 2B`) averages **`6.72 ± 5.10 s`** (**2.31× slower** overall, with `4.5065 s` extra `spawn` + CUDA context startup overhead) and consumes **`2,131.0 MB`** total GPU VRAM—**+552 MB (+35.0%)** more than `Exp 2A-Prio` (`1,579.0 MB`).

### Progressive Resource Optimization (Exp 3)

Disabling autograd retention via `torch.inference_mode()` (`Stage 2`) drops peak allocated VRAM by **85.5%** (`10,696.15 MB` → `1,546.17 MB`). Adding `torch.amp.autocast('cuda')` (FP16), `batch_size=64`, and `torch.cuda.empty_cache()` (`Stage 3`) lowers peak allocated VRAM by **94.6%** (`579.17 MB`), cuts total `nvidia-smi` memory by **90.6%** (`11,131.0 MB` → `1,047.0 MB`), and speeds up inference by **18.6%** (`3.9811 s` → `3.3554 s`, **`357.64 img/s`**).

![Experiment 3: Resource Optimization Ablation](results/figures/exp3_optimization_ablation.png)

### Synchronization & Fault Recovery (Exp 4)

- **Exp 4AB (`Sync & Corrupt Input`):** All **`256 / 256`** valid images completed (`count_matches_valid: true`) with High-Priority tasks averaging `213.73 ms` vs. `668.69 ms` for Low-Priority tasks, while both corrupt files were cleanly isolated and logged under `threading.Lock`.
- **Exp 4C (`CUDA OOM Fallback`):** Submitting `512 × 512` at `batch_size=512` triggered a real hardware `CUDA out of memory` error (`Tried to allocate 4.00 GiB`, `3.38 GiB` free on the `14.56 GiB` T4). The handler cleared tensor references, ran `gc.collect()` + `torch.cuda.empty_cache()`, halved the batch (`512 → 256`), and processed all **`512 / 512`** images without crashing.

<details>
<summary>View captured fault logs and OOM recovery event from Tesla T4</summary>

- **Corrupt Input Isolation (`Exp 4AB`):**
  - `corrupt_empty.jpg` → `UnidentifiedImageError` (`cannot identify image file '.../corrupt_empty.jpg'`)
  - `corrupt_text.jpg` → `UnidentifiedImageError` (`cannot identify image file '.../corrupt_text.jpg'`)
- **CUDA OOM Recovery (`Exp 4C`):**
  - `attempted_batch_size`: `512`
  - `error`: `CUDA out of memory. Tried to allocate 4.00 GiB. GPU 0 has a total capacity of 14.56 GiB of which 3.38 GiB is free...`
  - `action`: `empty_cache + halve batch_size to 256`

</details>

## Why Do the Results Differ?

### 1. Process `spawn` and duplicated CUDA contexts carry heavy OS overhead

In `Exp 2B`, creating 2 separate OS processes requires **`4.5065 s`** of `spawn` initialization (`spawn_startup_sec`) before work even begins, and each process initializes its own CUDA context and `ResNet-50` copy on the single GPU. Notice that per-process `torch.cuda.max_memory_allocated()` looks small (`487.92 MB`), yet `nvidia-smi` exposes **`2,131.0 MB`** of combined physical VRAM—**35.0% higher** than `Exp 2A-Prio` (`1,579.0 MB`).

### 2. Threads + CUDA streams bypass GIL bottlenecks on I/O + GPU workloads

Although CPython's GIL serializes pure Python bytecode, `PIL` C-extension decoding, VFS `read()` system calls, and asynchronous `torch.cuda.Stream()` kernel launches all release the GIL. Two threads sharing one CUDA context overlap disk/PCIe transfers with GPU compute while `queue.PriorityQueue` lets urgent `batch=4` requests preempt queued `batch=64` background work.

### 3. Linux OS Page Cache warms up across repeated trials

Comparing Trial 1 against Trials 2–3 on the 1,200 disk JPEGs directly reflects Linux Page Cache warming: `Exp 2B` drops from **`12.6094 s`** (Trial 1) to **`3.8138 s`** (Trial 2) and **`3.7265 s`** (Trial 3), while `Exp 4AB` drops from **`0.9278 s`** (Trial 1) to **`0.6842 s`** (Trial 2) and **`0.6981 s`** (Trial 3).

### 4. Working set size, cache locality, and allocator fragmentation govern VRAM

With autograd enabled (`Exp 3 Stage 1`), PyTorch retains intermediate activations for backward passes, inflating the process **working set size** to `10,696.15 MB` (~74% of T4 VRAM). Enabling `torch.inference_mode()` eliminates dead activation pages (**−85.5%**), while FP16 half-precision (`autocast`) halves tensor footprints for better **L1/L2 cache locality** and `torch.cuda.empty_cache()` returns idle allocator blocks to limit fragmentation.

## How to Run

### 1. Run on Kaggle or Google Colab (Recommended for GPU Benchmarks)

Open [notebooks/AoL_OS_Group12_Pipeline.ipynb](notebooks/AoL_OS_Group12_Pipeline.ipynb) in Kaggle (`GPU P100` or `GPU T4 x2`, which auto-pins to `cuda:0`) or Google Colab (`T4 GPU`), then run all cells from top to bottom. Cell 1 automatically clones/pulls this repository into `/kaggle/working/repo` or `/content/repo`.

### 2. Run locally via CLI (PowerShell / Bash)

```powershell
git clone https://github.com/Davinchii53/Multi-Task-Batch-Image-Inference.git
cd Multi-Task-Batch-Image-Inference
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the benchmark suite or offline CPU smoke tests:

```powershell
# Full 3-trial GPU benchmark (downloads CIFAR-10 & pretrained ResNet-50 on first run)
.\.venv\Scripts\python.exe run_experiments.py --exp all --num-valid 1200 --trials 3

# Offline CPU smoke test (synthetic JPEGs, no pretrained weight download)
.\.venv\Scripts\python.exe run_experiments.py --exp all --num-valid 32 --oom-size 64 --oom-batch-size 48 --synthetic-offline --no-pretrained --cpu

# Unit and end-to-end smoke tests (4/4 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 3. Key CLI Arguments

| Flag | Default | Purpose |
| --- | --- | --- |
| `--exp` | `all` | Experiment group to run (`all`, `1`, `2`, `3`, or `4`) |
| `--num-valid` | `1200` | Number of valid images exported to `data/valid/` |
| `--trials` | `1` | Repeated trials to aggregate into `mean ± std` (use `3` for GPU benchmarks) |
| `--oom-size` / `--oom-batch-size` | `512` / `512` | High-resolution stress batch parameters for Exp 4C OOM recovery |
| `--synthetic-offline` / `--no-pretrained` | `False` | Offline smoke-test flags (skip CIFAR-10 / ImageNet downloads) |
| `--cpu` | `False` | Force CPU execution (`simulate_oom_above_batch=32` for Exp 4C verification) |

## Repository Structure

```text
Multi-Task-Batch-Image-Inference/
├── README.md
├── .gitignore
├── requirements.txt
├── run_experiments.py                        # CLI benchmark runner (Exp 1–4, multi-trial aggregation)
├── notebooks/
│   └── AoL_OS_Group12_Pipeline.ipynb         # Kaggle & Google Colab benchmark notebook
├── src/
│   ├── config.py                             # Environment detection, pinned cuda:0, PipelineConfig
│   ├── dataset.py                            # 3-part CIFAR-10 disk export & per-image error isolation
│   ├── metrics.py                            # CUDA memory, nvidia-smi polling, JSON & chart export
│   └── pipeline.py                           # Exp 1–4 implementations, PriorityQueue, CUDA streams, OOM halving
├── tests/
│   └── test_pipeline_smoke.py                # Offline unit & end-to-end smoke tests (4 tests)
├── data/                                     # Local dataset cache; ignored by Git
└── results/
    ├── benchmark_results_tesla_t4.json       # Saved 3-trial Kaggle Tesla T4 telemetry
    └── figures/                              # Architecture diagram & benchmark PNG charts
        ├── q1_architecture_diagram.png
        ├── exp2_concurrency_vs_parallelism.png
        └── exp3_optimization_ablation.png
```

## Environment & Scope of Interpretation

| Component | Stored Kaggle Run Environment |
| --- | --- |
| OS | `Linux-6.18.55+-x86_64-with-glibc2.39` (`spawn` for Exp 2B) |
| CPU | `4` logical vCPUs |
| GPU | NVIDIA `Tesla T4` (`14,911.69 MB` VRAM, `40` SMs; pinned to `cuda:0` on 2-GPU host) |
| Python | `3.13.16` (CPython with GIL) |
| PyTorch / CUDA / cuDNN | `2.11.0+cu130` / CUDA `13.0` / cuDNN `92700` |
| Model / Workload | Pretrained `ResNet-50` (`eval` mode), `1,200` exported `CIFAR-10` JPEGs (`224×224`) |
| Group 12 Members | Deas Putra Fajar Ramadhan (`2802502315`), Nara Samuel Parmonangan Sianturi (`2802524101`), Kelvin Nabil Anshary (`2802402546`) |

These measurements apply to the single-GPU Linux container environment and `1,200`-image workload described above. Because CUDA execution is asynchronous and non-deterministic, and because Trial 1 reflects cold OS Page Cache reads before Trials 2–3 hit cached pages, multi-trial `mean ± std` values should be interpreted alongside per-trial breakdowns and `nvidia-smi` device-wide VRAM readings.

**Use priority-scheduled threads with `inference_mode()` and FP16 AMP—not multi-process CUDA contexts—when low-latency responsiveness and VRAM efficiency matter on a single GPU.**
