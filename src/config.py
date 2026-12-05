"""Shared configuration and OS/GPU environment detection."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any

import torch


def default_base_dir() -> Path:
    """Use /kaggle/working on Kaggle, otherwise use the local repository root."""
    kaggle_dir = Path("/kaggle/working")
    if kaggle_dir.exists() and os.access(kaggle_dir, os.W_OK):
        return kaggle_dir
    return Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """Central configuration for dataset generation and Experiments 1-4."""

    base_dir: Path = field(default_factory=default_base_dir)
    num_valid_images: int = 1200
    image_format: str = "jpg"
    input_size: int = 224
    oom_stress_size: int = 512
    oom_stress_batch_size: int = 512

    baseline_batch_size: int = 128
    optimized_batch_size: int = 64
    high_priority_batch_size: int = 4
    low_priority_batch_size: int = 64

    num_threads: int = 2
    num_processes: int = 2
    max_gpu_workers: int = 2

    pin_device_index: int = 0
    prefer_cuda: bool = True
    seed: int = 42

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def valid_dir(self) -> Path:
        return self.data_dir / "valid"

    @property
    def fault_dir(self) -> Path:
        return self.data_dir / "fault_test"

    @property
    def raw_cache_dir(self) -> Path:
        return self.data_dir / "raw_cifar10"

    @property
    def output_dir(self) -> Path:
        return self.base_dir / "results"

    def resolve_device(self) -> torch.device:
        """Select a single pinned CUDA device (cuda:0) or fall back to CPU."""
        if self.prefer_cuda and torch.cuda.is_available():
            count = torch.cuda.device_count()
            idx = self.pin_device_index if self.pin_device_index < count else 0
            return torch.device(f"cuda:{idx}")
        return torch.device("cpu")


def collect_environment_info(device: torch.device) -> Dict[str, Any]:
    """Capture OS, CPU, Python, PyTorch, and GPU hardware metadata."""
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_vram_mb": round(props.total_memory / (1024**2), 2),
                "gpu_multi_processor_count": props.multi_processor_count,
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
            }
        )
    return info
