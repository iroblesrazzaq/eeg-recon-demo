from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


def nmse(x: np.ndarray, x_hat: np.ndarray, eps: float = 1e-6) -> float:
    mse = float(np.mean((x - x_hat) ** 2, dtype=np.float64))
    var = float(np.var(x, dtype=np.float64))
    return float(mse / (var + eps))


class ReconModel:
    def reconstruct(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        raise NotImplementedError


class MockBaseModel(ReconModel):
    def __init__(self, n_channels: int, sigma: float = 0.12, seed: int = 11) -> None:
        self.n_channels = int(n_channels)
        self.sigma = float(sigma)
        self.alpha = np.full((self.n_channels, 1), 0.92, dtype=np.float32)
        self.beta = np.full((self.n_channels, 1), 0.03, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def reconstruct(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        noise = self.rng.normal(0.0, self.sigma, size=x.shape).astype(np.float32)
        x_hat = (self.alpha * x + self.beta + noise).astype(np.float32)
        loss = nmse(x, x_hat)
        dt = (time.perf_counter() - t0) * 1000.0
        return x_hat, {"loss": loss, "latency_ms": dt}


@dataclass(slots=True)
class MockSnapshot:
    alpha: np.ndarray
    beta: np.ndarray


class MockTTTModel(ReconModel):
    def __init__(self, n_channels: int, sigma: float = 0.08, seed: int = 17) -> None:
        self.n_channels = int(n_channels)
        self.sigma = float(sigma)
        self._base_alpha = np.full((self.n_channels, 1), 0.92, dtype=np.float32)
        self._base_beta = np.full((self.n_channels, 1), 0.03, dtype=np.float32)
        self.alpha = self._base_alpha.copy()
        self.beta = self._base_beta.copy()
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self.alpha[:] = self._base_alpha
        self.beta[:] = self._base_beta

    def snapshot(self) -> MockSnapshot:
        return MockSnapshot(alpha=self.alpha.copy(), beta=self.beta.copy())

    def restore(self, snapshot: MockSnapshot) -> None:
        self.alpha[:] = snapshot.alpha
        self.beta[:] = snapshot.beta

    def reconstruct(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        noise = self.rng.normal(0.0, self.sigma, size=x.shape).astype(np.float32)
        x_hat = (self.alpha * x + self.beta + noise).astype(np.float32)
        loss = nmse(x, x_hat)
        dt = (time.perf_counter() - t0) * 1000.0
        return x_hat, {"loss": loss, "latency_ms": dt}

    def update(self, x: np.ndarray, steps: int, lr: float, grad_clip: float) -> float:
        if steps <= 0:
            x_hat, info = self.reconstruct(x)
            return float(info["loss"])

        loss = 0.0
        for _ in range(steps):
            noise = self.rng.normal(0.0, self.sigma, size=x.shape).astype(np.float32)
            x_hat = (self.alpha * x + self.beta + noise).astype(np.float32)
            err = x_hat - x
            var = float(np.var(x, dtype=np.float64)) + 1e-6

            grad_alpha = (2.0 * np.mean(err * x, axis=1, keepdims=True, dtype=np.float32)) / var
            grad_beta = (2.0 * np.mean(err, axis=1, keepdims=True, dtype=np.float32)) / var

            grad_alpha = np.clip(grad_alpha, -grad_clip, grad_clip)
            grad_beta = np.clip(grad_beta, -grad_clip, grad_clip)

            self.alpha = (self.alpha - lr * grad_alpha).astype(np.float32)
            self.beta = (self.beta - lr * grad_beta).astype(np.float32)

            loss = nmse(x, x_hat)
        return float(loss)


class RealModel(ReconModel):
    def __init__(self) -> None:
        self.torch = None
        self.device = "cpu"
        try:
            import torch  # type: ignore

            self.torch = torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        except Exception:
            self.torch = None
            self.device = "cpu"

    def reconstruct(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        x_hat = x.astype(np.float32, copy=True)
        loss = nmse(x, x_hat)
        dt = (time.perf_counter() - t0) * 1000.0
        return x_hat, {"loss": loss, "latency_ms": dt, "device": self.device}


class RealTTTModel(RealModel):
    def update(self, x: np.ndarray, steps: int, lr: float, grad_clip: float) -> float:
        _ = (steps, lr, grad_clip)
        x_hat, info = self.reconstruct(x)
        return float(info["loss"])

    def reset(self) -> None:
        return

    def snapshot(self) -> object:
        return object()

    def restore(self, snapshot: object) -> None:
        _ = snapshot
        return
