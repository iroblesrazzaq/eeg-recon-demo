from __future__ import annotations

import numpy as np


class ReconStitcher:
    """Weighted overlap-add stitcher with validity/tail masking."""

    def __init__(
        self,
        n_channels: int,
        capacity: int,
        window_samples: int,
        valid_wsum_threshold: float = 0.9,
    ) -> None:
        self.n_channels = int(n_channels)
        self.capacity = int(capacity)
        self.window_samples = int(window_samples)
        self.valid_wsum_threshold = float(valid_wsum_threshold)

        window = np.hanning(self.window_samples).astype(np.float32)
        if self.window_samples <= 1:
            window = np.ones((self.window_samples,), dtype=np.float32)
        self.window = window
        self.wsum_ref = float(max(np.max(self.window), 1e-6))

        self.recon_sum = np.zeros((self.n_channels, self.capacity), dtype=np.float32)
        self.recon_wsum = np.zeros((self.capacity,), dtype=np.float32)
        self.stamp = np.full((self.capacity,), -1, dtype=np.int64)

    def clear(self) -> None:
        self.recon_sum.fill(0.0)
        self.recon_wsum.fill(0.0)
        self.stamp.fill(-1)

    def add_window(self, x_hat: np.ndarray, end_idx: int) -> None:
        if x_hat.shape != (self.n_channels, self.window_samples):
            raise ValueError("x_hat shape mismatch")

        start_idx = int(end_idx) - self.window_samples
        if start_idx < 0:
            raise ValueError("end_idx too small")

        for t in range(self.window_samples):
            abs_idx = start_idx + t
            phys = abs_idx % self.capacity
            if self.stamp[phys] != abs_idx:
                self.recon_sum[:, phys] = 0.0
                self.recon_wsum[phys] = 0.0
                self.stamp[phys] = abs_idx
            w = self.window[t]
            self.recon_sum[:, phys] += x_hat[:, t] * w
            self.recon_wsum[phys] += w

    def extract_range(
        self,
        start_idx: int,
        end_idx: int,
        tail_trim_samples: int,
    ) -> np.ndarray:
        start = int(start_idx)
        end = int(end_idx)
        if end <= start:
            return np.empty((self.n_channels, 0), dtype=np.float32)

        idx = np.arange(start, end, dtype=np.int64)
        phys = idx % self.capacity
        present = self.stamp[phys] == idx

        wsum = self.recon_wsum[phys]
        denom = np.maximum(wsum, 1e-6)
        recon = (self.recon_sum[:, phys] / denom).astype(np.float32, copy=False)

        valid_wsum = wsum >= (self.valid_wsum_threshold * self.wsum_ref)
        valid = present & valid_wsum

        trim = max(0, int(tail_trim_samples))
        if trim > 0:
            trim = min(trim, valid.size)
            valid[-trim:] = False

        recon[:, ~valid] = np.nan
        return recon
