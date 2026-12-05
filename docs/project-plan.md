# Operating Systems (`COMP6716031`) — AoL Situation & Project Plan

**Course:** Operating Systems (`COMP6716031`) — Class `LA75 - LEC`  
**Instructor:** D6670 - Budi Juarto S.T., M.Kom.  
**AoL Group (`Group-12`):**
- Deas Putra Fajar Ramadhan (`2802502315`)
- Nara Samuel Parmonangan Sianturi (`2802524101`)
- Kelvin Nabil Anshary (`2802402546`)

---

## 1. Current Situation & Deadlines

There are **two** deliverables tied to the AoL project:

### A. Session 11 Presentation & AoL Project (`Tugas Presentasi Materi OS dan Proyek AoL — OS LA75`)
- **Due Date:** **Tuesday, 08 Dec 2026, 11:00 UTC+7**
- **Type:** `THEORY: ASSIGNMENT` (100 pts)
- **Large Group:** `Presentasi OS LA75 — 4 Kelompok Besar-1` (**Kelompok 1 — File Management dan I/O Management**)
- **What is needed:**
  1. Collaborate with Kelompok 1 on **one shared Canva PPT** covering Session 8–9 theory (*File organization, Storage allocation, I/O paths & buffering, Disk & RAID*) **plus** the AoL Project (objectives, program flow, key code parts, test results, and conclusions).
  2. Host the AoL project code in a **public GitHub repository** (include all sub-group repos if separate).
  3. One representative from Kelompok 1 replies to the Forum Class thread (`[OS LA75] Kelompok 1 — File Management dan I/O Management`) with the public Canva link, public GitHub link(s), and member names & roles, then submits the forum reply link in the Session 11 assignment.

### B. Main AoL Submission (`ASSESSMENT FORM AOL - Operating Systems 26.10`)
- **Due Date:** **Wednesday, 23 Dec 2026, 23:59 UTC+7**
- **Weight:** **25%** of course grade (`THEORY: Assurance of Learning`, Group Case Study)
- **Submission Format:** Document / Image / Archive / Video / Audio / ProgrammingCode (max 70 MB)
- **AI Use Policy (`Limited`):**
  - **Allowed:** Early brainstorming, keywords, initial report outline, background reading areas, planning group work.
  - **Required Form:** Must complete and submit `FM-BINUS-AE-FSM-144 - Declaration Form - 26.10.docx`.

---

## 2. AoL Requirements & Grading Breakdown (100 pts)

The case study frames the group as an **AI engineering team** running AI workloads (training or inference) on a GPU to compare **concurrent** vs. **parallel** execution, measure **VRAM** and **execution time**, optimize resource usage, and handle synchronization and failures.

**Summary:** The goal is **not** high AI classification accuracy—it is to **test, measure, optimize, and protect** how the **Operating System** manages CPU, RAM, Disk I/O, and GPU VRAM during AI inference workloads.

| Question | Focus Area | Weight | Key Criteria for Full Marks |
| :--- | :--- | :---: | :--- |
| **Q1 (LO 1)** | OS Components & Block Diagram | **10 pts** | Explain CPU scheduler, memory/VRAM manager (GPU driver/CUDA runtime), and I/O interrelationships; include a clear block diagram of process/thread → CUDA runtime → OS → GPU. |
| **Q2 (LO 2)** | Concurrency vs. Parallelism & Benchmarking | **35 pts** | Implement both concurrent (threads/streams sharing 1 GPU) and parallel (`multiprocessing`; CPU parallelism acceptable on single GPU) execution; manage task priorities; measure & compare **VRAM** and **execution time**. |
| **Q3 (LO 3)** | Optimization & OS Theory Connection | **15 pts** | Reduce VRAM footprint (batch size, mixed precision, cache release) and redundant compute; connect optimizations to fundamental OS memory management & scheduling concepts. |
| **Q4 (LO 4)** | Synchronization & Failure Handling | **40 pts** | Prevent interference using queues, semaphores, or locks; handle failures (e.g., CUDA OOM, corrupt input) with error flags or fallback paths. |

### Recommended Report Format
1. Table of Contents
2. Background
3. Literature Review / Theoretical Review
4. Weakness
5. Proposed Solution
6. References  
*(Plus the signed AI Use Declaration Form: `FM-BINUS-AE-FSM-144 - Declaration Form - 26.10.docx`)*

---

## 3. Confirmed Project Decisions

- **Title:** Multi-Task Batch Image Inference Pipeline with Priority Scheduling & OOM Fallback
- **Platform:** **Kaggle** (single GPU: `GPU P100` 16 GB, or pinning to `cuda:0` on `GPU T4 x2` 15 GB each; ~30 hours/week free GPU quota).
- **Stack & Model:** Python + **PyTorch** (`torch`, `torchvision`), pretrained **`ResNet-50`** (~98 MB weights).
- **Dataset:** Self-contained 3-part benchmark dataset built from **1,000–2,000 exported `CIFAR-10` test images** on disk + **2 corrupt files** + **1 oversized high-resolution OOM stress batch** (see [experiment-and-dataset-spec.md](experiment-and-dataset-spec.md)).

---

## 4. Action Plan

1. **By 06–07 Dec 2026 (For Session 11 Presentation — Due 08 Dec, 11:00 UTC+7):**
   - Build a working prototype of the PyTorch Kaggle notebook/script so you have real **program flow, key code snippets, and initial benchmark numbers/screenshots** for the slides.
   - Push the code to a **public GitHub repository** and share the link with Kelompok 1's representative for the Forum Class post.
   - Coordinate with **Kelompok 1** on the shared Canva PPT structure.
2. **09–20 Dec 2026 (For Main AoL Submission — Due 23 Dec, 23:59 UTC+7):**
   - Refine benchmarks (run multiple trials for clean averages and charts: Concurrent vs. Parallel, Baseline vs. Optimized, OOM recovery demo).
   - Write the full report following the 6-section format (written by your group per the Limited AI policy).
   - Fill out and sign the **AI Use Declaration Form** (`FM-BINUS-AE-FSM-144 - Declaration Form - 26.10.docx`).
3. **21–23 Dec 2026 (Buffer & Submit):**
   - Final proofread, verify all files (Report + Code + Declaration Form) are under 70 MB, and submit on Binusmaya.
