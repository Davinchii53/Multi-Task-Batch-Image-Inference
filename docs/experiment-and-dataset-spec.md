# Confirmed Benchmark Dataset & 4-Experiment Test Matrix

## 1. Confirmed 3-Part Benchmark Dataset

Because this AoL evaluates **OS resource management, scheduling, I/O, VRAM, and fault tolerance** (not model accuracy), the dataset is designed to be **100% self-contained in Kaggle**, fast to reproduce, and able to trigger real OS Disk I/O and failure cases.

### Part A — Main Valid Workload (`CIFAR-10` Exported to Disk)
- **Source:** `torchvision.datasets.CIFAR10` (test split, ~170 MB download).
- **Size:** **1,000–2,000 images** exported to `/kaggle/working/data/valid/` as `.jpg`/`.png` files.
- **Preprocessing at Inference Time:** Read from disk and resize to **`224×224`** (standard `ResNet-50` input).
- **Why export to disk first?** Reading real image files from `/kaggle/working/` exercises the **OS File System, OS Page Cache, and CPU image decoding**, rather than bypassing OS I/O with pre-loaded in-memory tensors.
- *(Optional note: Can swap the input directory to an attached Kaggle image dataset such as Intel Image Classification or Imagenette if native high-res `.jpg` files are desired later; pipeline code stays identical.)*

### Part B — Corrupt Input Fault Cases (For Q4)
Placed in `/kaggle/working/data/fault_test/` and mixed into the inference queue:
1. `corrupt_empty.jpg` — a **0-byte** empty file.
2. `corrupt_text.jpg` — plain garbage text saved with a `.jpg` extension.
- **Expected outcome:** Worker catches decode failure, sets `error_flag = True`, logs filename + error under `threading.Lock`, skips the corrupt file cleanly, and completes all remaining valid tasks.

### Part C — Oversized Batch Stress Case (For Q4 CUDA OOM Fallback)
- **Input:** Valid images resized to higher resolution (`384×384` or `512×512`) packed into an intentionally oversized batch (e.g., `batch_size = 512` or `1024`) fed into `ResNet-50`.
- **Expected outcome:** Reliably exceeds Kaggle's 15–16 GB VRAM to raise `torch.OutOfMemoryError`, triggering cache cleanup (`torch.cuda.empty_cache()`), `oom_fallback_flag = True`, and automatic **batch-size halving** retry (with CPU fallback if batch size `1` still fails).

---

## 2. Environment & Model Baseline

- **Platform:** Kaggle Notebook with **1 active GPU**:
  - `GPU P100` (16 GB VRAM), **or** `GPU T4 x2` pinned to a single device (`cuda:0`, 15 GB VRAM) so multi-worker single-GPU contention is cleanly isolated.
- **Model:** Pretrained `ResNet-50` (`torchvision.models.resnet50`).
- **Rule for Fair Comparison:** Experiments 1–3 use the exact same valid image workload so execution time and VRAM comparisons are apples-to-apples.

---

## 3. The 4-Experiment Test Matrix

### Experiment 1: Baseline Sequential Run *(Reference Point)*
- **Setup:** 1 thread, sequential loop, FP32 precision, gradients enabled (no `torch.inference_mode()`), large batch size (e.g., `64` or `128`), no `torch.cuda.empty_cache()`.
- **Metrics Recorded:**
  - Total execution time (seconds) & throughput (images/sec)
  - Peak allocated VRAM (`torch.cuda.max_memory_allocated()`)
  - Peak reserved VRAM (`torch.cuda.max_memory_reserved()`)

### Experiment 2: Concurrency vs. Parallelism & Task Priority *(Q2 — 35 pts)*
Workload mixes **High-Priority** urgent tasks (small batch, e.g., `batch_size = 4`) and **Low-Priority** background tasks (heavy batch, e.g., `batch_size = 64`):
- **2A — Concurrent Mode (`threading` + `PriorityQueue` + CUDA Streams):**
  - 2 worker threads in 1 process sharing 1 GPU.
  - Each worker uses its own `torch.cuda.Stream()`, and `PriorityQueue` ensures High-Priority tasks preempt Low-Priority tasks in the queue.
  - **Metrics:** Total time, throughput, Peak VRAM, and **High-Priority latency** (enqueue → completion while background work runs).
- **2B — Parallel Mode (`torch.multiprocessing` with `spawn`):**
  - 2 separate OS processes running across CPU cores.
  - **Expected OS observations:** True multi-core CPU image decoding (no shared GIL), higher RAM usage, and **higher total VRAM** due to per-process CUDA contexts + GPU time-slicing contention on 1 GPU.
  - **Metrics:** Same metrics as 2A, plus **`nvidia-smi`** total GPU memory across processes.

### Experiment 3: Resource Optimization & OS Theory *(Q3 — 15 pts)*
Run the same batch workload across 3 progressive configurations to isolate each optimization's impact:
1. **Unoptimized Baseline:** FP32 + autograd enabled + large batch.
2. **+ Working Set Reduction:** Enable `torch.inference_mode()`.
3. **+ Cache Locality & Memory Cleanup:** Enable `torch.amp.autocast('cuda')` (FP16) + tuned batch size + `torch.cuda.empty_cache()`.
- **Deliverable:** Comparison table & bar chart of **Peak VRAM (MB)** and **Execution Time (s)** across stages 1 → 2 → 3, linked to working set size, cache locality, and allocator fragmentation.

### Experiment 4: Synchronization & Failure Handling *(Q4 — 40 pts)*
Verify thread safety and fault tolerance under stress:
- **4A — Synchronization Verification:**
  - Multiple threads share `PriorityQueue`, `threading.Semaphore(max_gpu_workers)`, and `threading.Lock` protecting shared `results` and `error_log`.
  - **Pass criteria:** Processed image count == expected valid count (no lost updates/race conditions) and High-Priority tasks finish before Low-Priority tasks.
- **4B — Corrupt Input Test:**
  - Enqueue `corrupt_empty.jpg` and `corrupt_text.jpg` alongside valid images.
  - **Pass criteria:** Errors are caught, `error_flag = True` and details logged under `Lock`, bad files skipped, and remaining valid items complete without worker crashes.
- **4C — CUDA OOM Fallback Test:**
  - Submit the oversized high-res batch (`384×384` or `512×512`, `batch_size = 512` or `1024`).
  - **Pass criteria:** Catch `torch.OutOfMemoryError`, delete failed tensors, run `torch.cuda.empty_cache()`, set `oom_fallback_flag = True`, and halve batch size until completion (or fall back to CPU).
