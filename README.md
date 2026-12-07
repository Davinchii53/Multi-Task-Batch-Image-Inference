# Operating Systems (`COMP6716031`) — AoL Project (`Group-12`)

**Course:** Operating Systems (`COMP6716031`) — Class `LA75 - LEC`  
**Instructor:** D6670 - Budi Juarto S.T., M.Kom.  
**Group (`Group-12`):**
- Deas Putra Fajar Ramadhan (`2802502315`)
- Nara Samuel Parmonangan Sianturi (`2802524101`)
- Kelvin Nabil Anshary (`2802402546`)

---

## Project Title
**Multi-Task Batch Image Inference Pipeline with Priority Scheduling & OOM Fallback**

## Confirmed Technical Stack & Decisions
- **Execution Platform:** **Kaggle** (single GPU: `GPU P100` 16 GB, or pinning to `cuda:0` on `GPU T4 x2` 15 GB each; ~30 hours/week free GPU quota).
- **Framework & Model:** Python + PyTorch (`torch`, `torchvision`), **`ResNet-50`** (pretrained, ~98 MB weights).
  - *Why `ResNet-50`?* Larger activations/weights than tiny models like `MobileNetV3-Small`, making VRAM differences across batch sizes, FP32 vs. FP16, and intentional OOM recovery clearly measurable on a 15–16 GB GPU.
- **Confirmed Benchmark Dataset (3-Part Setup):**
  1. **Valid Workload:** `CIFAR-10` test split (`1,000–2,000` images) exported to `/kaggle/working/data/valid/` as `.jpg`/`.png` files and loaded/resized to `224×224` during inference (exercises real OS Disk I/O, Page Cache, and CPU decoding).
  2. **Corrupt Input Fault Test (Q4):** 2 intentionally broken files in `/kaggle/working/data/fault_test/` (`corrupt_empty.jpg` as 0-byte file, `corrupt_text.jpg` as plain text with `.jpg` extension).
  3. **CUDA OOM Stress Case (Q4):** Valid images resized to high resolution (`384×384` or `512×512`) submitted in an oversized batch (`batch_size = 512` or `1024`) to exceed 15–16 GB VRAM and verify OOM recovery.

## Workspace Documentation (Exported from Planning Session)
- [Project Plan & Deadlines](docs/project-plan.md) — Course context, deadlines (Dec 8 & Dec 23), rubric breakdown (Q1–Q4), Limited AI policy notes, and action plan.
- [OS Foundations & Q1 Architecture](docs/os-foundations-and-architecture.md) — Core OS concepts behind AI inference, Q1 4-layer block diagram, Q2 concurrency vs. parallelism theory, Q3 OS memory/scheduling links, and Q4 synchronization & fault-tolerance primitives.
- [Dataset & 4-Experiment Specification](docs/experiment-and-dataset-spec.md) — Confirmed 3-part dataset layout and step-by-step experimental design for Experiments 1–4.
- [W.I.P. Foundation Report](docs/WIP_AoL_Report_Group12.docx) — 6-section AoL report (`a–f`) populated with Kaggle `Tesla T4` findings and embedded charts.
- [Report Expansion Guide (Sections c–e)](docs/report-expansion-guide.md) — OS-theory talking points, exact Kaggle analysis angles, code walkthrough references, and Dec 23 submission checklist.
- [Kaggle Tesla T4 Benchmark JSON](docs/figures/benchmark_results_tesla_t4.json) — Raw Kaggle `Tesla T4` telemetry alongside the 3 standalone PNG figures in `docs/figures/` (`q1_architecture_diagram.png`, `exp2_concurrency_vs_parallelism.png`, `exp3_optimization_ablation.png`).

## Pipeline Structure & Usage
- `src/config.py` — Hardware/environment inspection and `PipelineConfig` (auto-detects `/kaggle/working`, pins single GPU `cuda:0`).
- `src/dataset.py` — Exports `CIFAR-10` test images to disk, creates `corrupt_empty.jpg` & `corrupt_text.jpg`, and isolates per-image decode failures.
- `src/metrics.py` — Collects `torch.cuda` peak memory, `nvidia-smi` multi-process VRAM peaks, priority latency, JSON export, and matplotlib charts.
- `src/pipeline.py` — Implements Experiments 1–4 (`run_baseline_sequential`, `run_concurrent_threads`, `run_parallel_multiprocessing`, `run_optimization_ablation`, `run_fault_tolerance_suite`).
- `run_experiments.py` — CLI entrypoint (`python run_experiments.py --exp all`).
- `notebooks/AoL_OS_Group12_Pipeline.ipynb` — Kaggle-ready notebook (`GPU P100` or `GPU T4 x2`).

### Quick Commands
```bash
# Run full Kaggle benchmark (3 trials, FIFO vs Priority + Exp 1-4 on GPU)
python run_experiments.py --exp all --num-valid 1200 --trials 3

# Offline local CPU smoke test (synthetic JPEGs, no pretrained weights download)
python run_experiments.py --exp all --num-valid 32 --oom-size 64 --oom-batch-size 48 --synthetic-offline --no-pretrained --cpu

# Unit & end-to-end smoke tests
python -m unittest discover -s tests -v
```
