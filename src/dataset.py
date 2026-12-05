"""3-part benchmark dataset setup and fault-isolated disk image loader."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .config import PipelineConfig

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _export_cifar10_valid_images(
    valid_dir: Path,
    raw_cache_dir: Path,
    num_images: int,
    image_format: str,
) -> List[Path]:
    from torchvision.datasets import CIFAR10

    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = CIFAR10(root=str(raw_cache_dir), train=False, download=True)
    total = min(num_images, len(dataset))
    ext = image_format.lower().lstrip(".")

    exported: List[Path] = []
    for idx in range(total):
        img, _ = dataset[idx]
        out_path = valid_dir / f"cifar10_{idx:05d}.{ext}"
        if ext in ("jpg", "jpeg"):
            img.convert("RGB").save(out_path, format="JPEG", quality=92)
        else:
            img.convert("RGB").save(out_path, format="PNG")
        exported.append(out_path)
    return exported


def _generate_synthetic_valid_images(
    valid_dir: Path,
    num_images: int,
    image_format: str,
    seed: int = 42,
) -> List[Path]:
    """Offline fallback for local smoke tests without downloading CIFAR-10."""
    rng = np.random.default_rng(seed)
    ext = image_format.lower().lstrip(".")
    exported: List[Path] = []
    for idx in range(num_images):
        arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        out_path = valid_dir / f"synthetic_{idx:05d}.{ext}"
        if ext in ("jpg", "jpeg"):
            img.save(out_path, format="JPEG", quality=90)
        else:
            img.save(out_path, format="PNG")
        exported.append(out_path)
    return exported


def create_corrupt_test_files(fault_dir: Path) -> List[Path]:
    """Create the two intentional fault-test files for Q4 verification."""
    fault_dir.mkdir(parents=True, exist_ok=True)
    empty_file = fault_dir / "corrupt_empty.jpg"
    empty_file.write_bytes(b"")

    text_file = fault_dir / "corrupt_text.jpg"
    text_file.write_text(
        "CORRUPT_INPUT_TEST: plain ASCII text disguised with a .jpg extension.\n",
        encoding="utf-8",
    )
    return [empty_file, text_file]


def prepare_benchmark_dataset(
    config: PipelineConfig,
    force_regenerate: bool = False,
    synthetic_if_offline: bool = False,
) -> Tuple[List[Path], List[Path]]:
    """Prepare Part A (valid disk images) and Part B (corrupt fault files).

    Part C (oversized high-res OOM batch) reuses valid image paths at
    config.oom_stress_size and config.oom_stress_batch_size.
    """
    config.valid_dir.mkdir(parents=True, exist_ok=True)
    ext = config.image_format.lower().lstrip(".")

    existing_valid = sorted(config.valid_dir.glob(f"*.{ext}"))
    if not force_regenerate and len(existing_valid) >= config.num_valid_images:
        valid_paths = existing_valid[: config.num_valid_images]
    else:
        for old_file in config.valid_dir.glob("*"):
            if old_file.is_file():
                old_file.unlink()
        if synthetic_if_offline:
            valid_paths = _generate_synthetic_valid_images(
                config.valid_dir,
                config.num_valid_images,
                config.image_format,
                seed=config.seed,
            )
        else:
            valid_paths = _export_cifar10_valid_images(
                config.valid_dir,
                config.raw_cache_dir,
                config.num_valid_images,
                config.image_format,
            )

    fault_paths = create_corrupt_test_files(config.fault_dir)
    return valid_paths, fault_paths


def load_and_preprocess_image(path: Path, target_size: int) -> torch.Tensor:
    """Read an image file from disk, decode via PIL, resize, and normalize."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def load_batch_with_isolation(
    paths: Sequence[Path],
    target_size: int,
    error_log: Optional[List[Dict[str, str]]] = None,
    lock: Optional[threading.Lock] = None,
) -> Tuple[Optional[torch.Tensor], List[Path], List[Dict[str, str]]]:
    """Decode a batch of image paths while isolating per-file decode errors."""
    tensors: List[torch.Tensor] = []
    valid_paths: List[Path] = []
    batch_errors: List[Dict[str, str]] = []

    for path in paths:
        try:
            tensors.append(load_and_preprocess_image(path, target_size))
            valid_paths.append(path)
        except Exception as exc:  # noqa: BLE001 — catches PIL/OS decode errors cleanly
            record = {
                "file": path.name,
                "path": str(path),
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            batch_errors.append(record)
            if error_log is not None:
                if lock is not None:
                    with lock:
                        error_log.append(record)
                else:
                    error_log.append(record)

    if not tensors:
        return None, valid_paths, batch_errors
    return torch.stack(tensors, dim=0), valid_paths, batch_errors
