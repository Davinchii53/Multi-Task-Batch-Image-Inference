# OS Foundations & Q1 Architecture Blueprint

## 1. High-Level Data Flow During AI Inference

Python never talks to the disk or GPU directly. Every operation passes through the **Operating System** and device drivers:

```text
[Disk / Storage]
   │  (1) OS File System & I/O Manager (reads image bytes -> OS Page Cache)
   ▼
[System RAM (User Space)]
   │  (2) CPU Scheduler runs Python Process / Threads (decodes & resizes images)
   ▼
[CUDA Runtime & GPU Driver (OS Kernel Boundary)]
   │  (3) Copies tensors over PCIe bus + allocates VRAM pages
   ▼
[GPU Hardware (VRAM + Streaming Multiprocessors)]
      (4) GPU executes matrix math (CUDA Streams / Contexts)
```

---

## 2. Q1: 4-Layer Architecture & Block Diagram (10 pts)

Kaggle notebooks execute inside a **Linux container**. The architecture splits into four layers:

```text
+-----------------------------------------------------------------------+
|  1. APPLICATION LAYER (User Space)                                    |
|  - Producer: Enqueues image inference tasks (High vs. Low priority)   |
|  - Workers:  Threads (shared memory) OR Processes (isolated memory)   |
|  - Sync:     PriorityQueue, Semaphore (GPU slots), Lock (shared logs) |
+-----------------------------------+-----------------------------------+
                                    |  Python calls PyTorch API
                                    v
+-----------------------------------------------------------------------+
|  2. RUNTIME & FRAMEWORK LAYER (User Space Libraries)                  |
|  - PyTorch Engine: Builds ops, manages CUDA Streams & AMP (FP16)      |
|  - PyTorch Caching Allocator: Reuses freed VRAM blocks without asking |
|    the GPU driver every iteration (reduces allocation latency)        |
|  - CUDA Runtime / cuDNN: Translates tensor ops into GPU kernels       |
+-----------------------------------+-----------------------------------+
                                    |  System Calls (read, mmap, ioctl)
                                    v
+-----------------------------------------------------------------------+
|  3. OPERATING SYSTEM KERNEL & DRIVER LAYER                            |
|  - CPU Scheduler (Linux CFS): Time-slices threads/processes on cores  |
|  - Virtual Memory & Page Cache: Caches disk image files in System RAM |
|  - File System / I/O Manager: Reads image bytes from storage          |
|  - NVIDIA Kernel Driver: Allocates physical VRAM pages, manages GPU   |
|    contexts, and schedules hardware command queues                    |
+-----------------------------------+-----------------------------------+
                                    |  PCIe Bus (DMA Transfers)
                                    v
+-----------------------------------------------------------------------+
|  4. HARDWARE LAYER                                                    |
|  - Multi-Core CPU + System RAM                                        |
|  - Single NVIDIA GPU: VRAM (Global Memory) + Streaming Multiprocessors|
+-----------------------------------------------------------------------+
```

### The Three OS Pillars & Interrelationships
1. **I/O Subsystem ↔ CPU Scheduler:**
   - Reading `.jpg`/`.png` files from disk issues blocking I/O system calls. The OS CPU scheduler moves a waiting thread out of the runnable state and switches the CPU core to another ready thread. Once disk bytes arrive in the **OS Page Cache** (in RAM), the thread becomes runnable again (repeated reads hit the Page Cache directly).
2. **Virtual Memory (System RAM) ↔ VRAM Manager (GPU Driver / CUDA):**
   - System RAM is managed by the OS Virtual Memory Manager (paging, page tables, user-space vs. kernel-space).
   - GPU VRAM is managed by the NVIDIA kernel driver and CUDA Runtime, with PyTorch's **caching allocator** reusing freed VRAM blocks to avoid expensive driver allocation calls every batch.
   - Tensors cross from RAM to VRAM over the **PCIe bus** via **DMA (Direct Memory Access)**.
3. **CPU Scheduler ↔ GPU Execution (Asynchronous Launches):**
   - CUDA kernel launches from Python are **asynchronous**: a CPU worker pushes operations into a **CUDA Stream** (`torch.cuda.Stream`) and continues while the GPU executes. The CPU only waits when calling `torch.cuda.synchronize()` or copying outputs back from VRAM to RAM.

---

## 3. Q2: Concurrency vs. Parallelism on a Single GPU (35 pts)

- **Concurrency (Structure / Interleaving):**
  - Multiple tasks make progress over the same period by sharing resources and overlapping wait times (e.g., disk/PCIe transfer overlapping GPU compute).
  - **In this project (`threading.Thread`):** Worker threads inside **one Python process** share System RAM and a **single CUDA context**. Separate `torch.cuda.Stream()` objects allow High-Priority and Low-Priority work to interleave without stalling behind one another.
  - **Python GIL note:** Python's Global Interpreter Lock serializes pure Python bytecode, **but** C extensions (`PyTorch`, `NumPy`, CUDA kernel launches, and file I/O) release the GIL, allowing real concurrency for I/O + GPU workloads.

- **Parallelism (Simultaneous Execution):**
  - Multiple tasks execute simultaneously on separate physical hardware units (multiple CPU cores).
  - **In this project (`torch.multiprocessing` with `spawn`):** Each worker is an **independent OS process** with its own Python interpreter (no shared GIL → true multi-core CPU image decoding/preprocessing) and isolated virtual memory space.
  - **Single-GPU Catch:** Each process initializing CUDA on the same GPU creates its **own CUDA context** in VRAM (hundreds of MBs of extra VRAM overhead per process), and the GPU hardware must time-slice between contexts.
  - **Measurement note:** `torch.cuda.max_memory_allocated()` inside one process only reports that process's tensors; `nvidia-smi` captures total GPU VRAM across all processes/CUDA contexts.

### Core Metrics to Collect
- **Execution Time:** Wall-clock time (`time.perf_counter()`), throughput (images/sec), and **High-Priority latency** (enqueue → completion while background batches run).
- **VRAM Usage:**
  - `torch.cuda.memory_allocated()` — live tensors currently in VRAM.
  - `torch.cuda.max_memory_allocated()` — peak VRAM allocated (determines OOM risk).
  - `torch.cuda.memory_reserved()` — total VRAM held by PyTorch's caching allocator.
  - `nvidia-smi` — total device VRAM usage across processes (essential for multiprocessing).

---

## 4. Q3: Resource Optimization Mapped to OS Theory (15 pts)

| Technique | What It Does in PyTorch | OS Theory Connection |
| :--- | :--- | :--- |
| **`torch.inference_mode()`** | Disables autograd graph tracking and intermediate activation retention. | Shrinks **Working Set Size** (less active memory needed per batch, lowering memory pressure and OOM risk). |
| **Tuned Batch Size** | Processes fewer tensors simultaneously in VRAM. | Keeps working set within physical VRAM limits (analogous to avoiding **thrashing** / excessive page faults in virtual memory). |
| **FP16 Mixed Precision (`torch.amp.autocast('cuda')`)** | Uses 16-bit floats instead of 32-bit floats where numerically safe. | Halves tensor footprint → improves **cache locality** (more data fits in GPU L1/L2 caches and memory bus bandwidth). |
| **`torch.cuda.empty_cache()`** | Releases unused cached blocks from PyTorch's allocator back to the CUDA driver. | Reduces **allocator fragmentation** and returns memory pages so other tasks/allocations can use them. |

---

## 5. Q4: Synchronization & Failure Handling (40 pts)

### Synchronization Primitives
- **`queue.PriorityQueue`:** Thread-safe producer–consumer queue ensuring High-Priority tasks (`priority = 1`) dequeue ahead of Low-Priority background tasks (`priority = 10`) without busy-waiting.
- **`threading.Semaphore(max_gpu_workers)`:** Bounded capacity gate limiting how many workers can allocate and run on the GPU simultaneously, preventing VRAM oversubscription.
- **`threading.Lock`:** Mutual exclusion protecting shared `results`, counters, `error_flag`, and `error_log` from race conditions.

### Failure Handling & Graceful Degradation
- **Corrupt Input Handling:** Catch image decode exceptions (e.g., 0-byte or non-image `.jpg` files), set `error_flag = True`, log the filename and error reason under `threading.Lock`, skip the bad item, and keep the worker alive for remaining tasks.
- **CUDA Out-of-Memory (`torch.OutOfMemoryError`) Fallback:** Catch OOM on oversized batches, delete failed batch tensors, call `torch.cuda.empty_cache()`, set `oom_fallback_flag = True`, and automatically **halve the batch size** (e.g., `1024 → 512 → 256...`) until inference succeeds (or fall back to CPU if even batch size `1` fails).
