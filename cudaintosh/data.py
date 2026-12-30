"""Tiny Shakespeare, character level.

The batches come from numpy so every backend (PyTorch on mps, PyTorch on CPU, MLX) sees exactly the same tokens.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _default_data_dir() -> Path:
    """$CUDAINTOSH_DATA if set; data/ in a source checkout; ~/.cache/cudaintosh for an installed package."""
    if "CUDAINTOSH_DATA" in os.environ:
        return Path(os.environ["CUDAINTOSH_DATA"])
    repo = Path(__file__).resolve().parent.parent
    if (repo / "pyproject.toml").exists():
        return repo / "data"
    return Path.home() / ".cache" / "cudaintosh"


DATA_DIR = _default_data_dir()


def download(data_dir: Path = DATA_DIR) -> Path:
    path = data_dir / "tinyshakespeare.txt"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"downloading tiny shakespeare to {path}")
        urllib.request.urlretrieve(URL, path)
    return path


@dataclass
class CharDataset:
    train: np.ndarray
    val: np.ndarray
    chars: list[str]

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


def load(data_dir: Path = DATA_DIR) -> CharDataset:
    text = download(data_dir).read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int32)
    n = int(0.9 * len(ids))
    return CharDataset(train=ids[:n], val=ids[n:], chars=chars)


class Batches:
    """Deterministic stream of random (x, y) windows as int32 numpy arrays."""

    def __init__(self, data: np.ndarray, batch_size: int, block_size: int, seed: int = 0):
        self.data = data
        self.batch_size = batch_size
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)
        self._offsets = np.arange(block_size + 1)

    def next(self) -> tuple[np.ndarray, np.ndarray]:
        starts = self.rng.integers(0, len(self.data) - self.block_size - 1, size=self.batch_size)
        windows = self.data[starts[:, None] + self._offsets]
        return windows[:, :-1], windows[:, 1:]
