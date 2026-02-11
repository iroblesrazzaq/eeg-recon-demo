from __future__ import annotations

import numpy as np


class RingBuffer:
    """Fixed-size float32 ring buffer addressed by absolute sample indices."""

    def __init__(self, n_channels: int, capacity: int) -> None:
        self.n_channels = int(n_channels)
        self.capacity = int(capacity)
        self.data = np.zeros((self.n_channels, self.capacity), dtype=np.float32)
        self.write_pos = 0
        self.total_samples = 0

    @property
    def latest_index(self) -> int:
        return self.total_samples

    @property
    def earliest_index(self) -> int:
        return max(0, self.total_samples - self.capacity)

    def append(self, chunk: np.ndarray) -> None:
        """Append chunk with shape (channels, samples)."""
        if chunk.ndim != 2:
            raise ValueError("chunk must be 2D")
        if chunk.shape[0] != self.n_channels:
            raise ValueError("channel mismatch")

        chunk = np.asarray(chunk, dtype=np.float32)
        n_samples = chunk.shape[1]
        if n_samples == 0:
            return

        if n_samples >= self.capacity:
            chunk = chunk[:, -self.capacity :]
            n_samples = self.capacity

        first = min(n_samples, self.capacity - self.write_pos)
        self.data[:, self.write_pos : self.write_pos + first] = chunk[:, :first]
        remaining = n_samples - first
        if remaining > 0:
            self.data[:, :remaining] = chunk[:, first:]

        self.write_pos = (self.write_pos + n_samples) % self.capacity
        self.total_samples += n_samples

    def read_range(self, start_idx: int, end_idx: int) -> np.ndarray:
        """Read [start_idx, end_idx) by absolute indices, clamped to available range."""
        start = max(int(start_idx), self.earliest_index)
        end = min(int(end_idx), self.latest_index)
        if end <= start:
            return np.empty((self.n_channels, 0), dtype=np.float32)

        idx = np.arange(start, end, dtype=np.int64)
        phys = idx % self.capacity
        return self.data[:, phys].astype(np.float32, copy=False)

    def read_last(self, n_samples: int) -> np.ndarray:
        n = max(0, int(n_samples))
        return self.read_range(self.latest_index - n, self.latest_index)

    def slice_seconds(self, seconds: float, fs_hz: float) -> np.ndarray:
        samples = int(round(float(seconds) * float(fs_hz)))
        return self.read_last(samples)
