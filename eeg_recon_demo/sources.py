from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eeg_recon_demo.config import LSLConfig, ReplayConfig, SynthConfig


@dataclass(slots=True)
class StreamInfo:
    fs_hz: int
    n_channels: int
    ch_names: list[str]
    chunk_samples: int


class StreamSource:
    def connect(self) -> StreamInfo:
        raise NotImplementedError

    def next_chunk(self) -> np.ndarray:
        """Returns float32 chunk shape (samples, channels)."""
        raise NotImplementedError

    def stop(self) -> None:
        return


class SynthSource(StreamSource):
    def __init__(self, config: SynthConfig, seed: int = 7) -> None:
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self._next_emit_monotonic: float | None = None
        self._phase = self.rng.uniform(0.0, 2.0 * np.pi, size=(config.n_channels,)).astype(np.float32)

    def connect(self) -> StreamInfo:
        ch_names = [f"Ch{i + 1:02d}" for i in range(self.config.n_channels)]
        return StreamInfo(
            fs_hz=self.config.fs_hz,
            n_channels=self.config.n_channels,
            ch_names=ch_names,
            chunk_samples=self.config.chunk_samples,
        )

    def next_chunk(self) -> np.ndarray:
        self._pace(self.config.chunk_samples, self.config.fs_hz)
        n = self.config.chunk_samples
        idx = np.arange(self.t, self.t + n, dtype=np.float32)[None, :]
        self.t += n

        freqs = np.linspace(6.0, 18.0, self.config.n_channels, dtype=np.float32)[:, None]
        carrier = np.sin((2.0 * np.pi * freqs * idx / self.config.fs_hz) + self._phase[:, None])
        harmonics = 0.3 * np.sin((2.0 * np.pi * (freqs * 0.5) * idx / self.config.fs_hz))
        slow = 0.2 * np.sin((2.0 * np.pi * 1.0 * idx / self.config.fs_hz))
        noise = self.rng.normal(0.0, 0.08, size=(self.config.n_channels, n)).astype(np.float32)

        chunk = (carrier + harmonics + slow + noise).astype(np.float32)
        return chunk.T

    def _pace(self, n_samples: int, fs_hz: int) -> None:
        duration = float(n_samples) / float(fs_hz)
        now = time.monotonic()
        if self._next_emit_monotonic is None:
            self._next_emit_monotonic = now + duration
            return
        sleep_s = self._next_emit_monotonic - now
        if sleep_s > 0:
            time.sleep(sleep_s)
        self._next_emit_monotonic += duration


class ReplaySource(StreamSource):
    def __init__(self, config: ReplayConfig) -> None:
        self.config = config
        self._data: np.ndarray | None = None
        self._fs_hz = 0
        self._ch_names: list[str] = []
        self._idx = 0
        self._next_emit_monotonic: float | None = None

    def connect(self) -> StreamInfo:
        path = Path(self.config.path)
        if not path.exists():
            raise FileNotFoundError(f"Replay file not found: {path}")

        payload = np.load(path, allow_pickle=True)
        if "data" not in payload or "fs_hz" not in payload:
            raise ValueError("Replay file must contain data and fs_hz")

        data = np.asarray(payload["data"], dtype=np.float32)
        if data.ndim != 2:
            raise ValueError("Replay data must have shape (n_samples, n_channels)")

        fs_hz = int(np.asarray(payload["fs_hz"]).item())
        if "ch_names" in payload:
            raw_names = payload["ch_names"].tolist()
            ch_names = [str(name) for name in raw_names]
        else:
            ch_names = [f"Ch{i + 1:02d}" for i in range(data.shape[1])]

        self._data = data
        self._fs_hz = fs_hz
        self._ch_names = ch_names
        self._idx = 0

        return StreamInfo(
            fs_hz=fs_hz,
            n_channels=data.shape[1],
            ch_names=ch_names,
            chunk_samples=self.config.chunk_samples,
        )

    def next_chunk(self) -> np.ndarray:
        if self._data is None:
            raise RuntimeError("ReplaySource not connected")

        self._pace(self.config.chunk_samples, self._fs_hz)

        n_total = self._data.shape[0]
        end = self._idx + self.config.chunk_samples
        if end <= n_total:
            chunk = self._data[self._idx : end]
            self._idx = end % n_total
            return chunk.astype(np.float32, copy=False)

        first = self._data[self._idx :]
        remaining = end - n_total
        second = self._data[:remaining]
        self._idx = remaining % n_total
        return np.concatenate([first, second], axis=0).astype(np.float32, copy=False)

    def _pace(self, n_samples: int, fs_hz: int) -> None:
        duration = float(n_samples) / float(fs_hz)
        now = time.monotonic()
        if self._next_emit_monotonic is None:
            self._next_emit_monotonic = now + duration
            return
        sleep_s = self._next_emit_monotonic - now
        if sleep_s > 0:
            time.sleep(sleep_s)
        self._next_emit_monotonic += duration


class LSLSource(StreamSource):
    def __init__(self, config: LSLConfig, chunk_samples: int = 25) -> None:
        self.config = config
        self.chunk_samples = chunk_samples
        self._inlet = None
        self._fs_hz = 0
        self._n_channels = 0
        self._ch_names: list[str] = []

    def connect(self) -> StreamInfo:
        try:
            import pylsl  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pylsl is not installed") from exc

        streams = pylsl.resolve_streams(wait_time=2.0)
        target = None
        for stream in streams:
            name_ok = self.config.name is None or stream.name() == self.config.name
            type_ok = self.config.type is None or stream.type() == self.config.type
            if name_ok and type_ok:
                target = stream
                break
        if target is None:
            raise RuntimeError("No matching LSL stream found")

        self._inlet = pylsl.StreamInlet(target)
        self._fs_hz = int(target.nominal_srate())
        self._n_channels = int(target.channel_count())
        self._ch_names = [f"Ch{i + 1:02d}" for i in range(self._n_channels)]

        return StreamInfo(
            fs_hz=self._fs_hz,
            n_channels=self._n_channels,
            ch_names=self._ch_names,
            chunk_samples=self.chunk_samples,
        )

    def next_chunk(self) -> np.ndarray:
        if self._inlet is None:
            raise RuntimeError("LSL source not connected")

        chunk, _timestamps = self._inlet.pull_chunk(timeout=1.0, max_samples=self.chunk_samples)
        if len(chunk) == 0:
            return np.empty((0, self._n_channels), dtype=np.float32)
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim != 2:
            raise RuntimeError("Invalid chunk from LSL")
        return arr

    def stop(self) -> None:
        self._inlet = None
