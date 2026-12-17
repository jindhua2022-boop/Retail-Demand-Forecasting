"""Random seed and run metadata helpers."""
import json
import os
import random
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .config import LOG_DIR, SEED

def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Request deterministic operations where supported.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_run_metadata(stage: str, seed: int = SEED, extra: dict | None = None) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if extra:
        record.update(extra)
    path = LOG_DIR / "run_metadata.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path
