from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from eeg_recon_demo.config import (
    ConfigRequest,
    PipelineConfig,
    RecalibrateRequest,
    StreamConnectRequest,
    merge_pipeline_config,
)
from eeg_recon_demo.models import MockBaseModel, MockTTTModel, RealModel, RealTTTModel
from eeg_recon_demo.preproc import StreamingPreprocessor
from eeg_recon_demo.ring_buffer import RingBuffer
from eeg_recon_demo.sources import LSLSource, ReplaySource, StreamInfo, StreamSource, SynthSource
from eeg_recon_demo.stitcher import ReconStitcher


@dataclass(slots=True)
class Runtime:
    source_name: str
    source: StreamSource
    stream_info: StreamInfo
    fs_hz: int
    n_channels: int
    ch_names: list[str]
    raw_buffer: RingBuffer
    preproc_buffer: RingBuffer
    preproc: StreamingPreprocessor
    base_stitcher: ReconStitcher
    ttt_stitcher: ReconStitcher
    window_samples: int
    hop_samples: int
    next_window_end: int | None = None


@dataclass(slots=True)
class Metrics:
    windows_seen: int = 0
    ttt_phase: str = "frozen"
    loss_base_last: float = math.nan
    loss_ttt_last: float = math.nan
    ratio_last: float = math.nan
    ratio_ema: float = math.nan
    latency_ms_base_last: float = math.nan
    latency_ms_ttt_last: float = math.nan
    dropped_samples: int = 0
    device: str = "cpu"


@dataclass(slots=True)
class History:
    timestamps: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    loss_base: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    loss_ttt: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    ratio: deque[float] = field(default_factory=lambda: deque(maxlen=600))


class BackendWorker:
    def __init__(self, service: "BackendService") -> None:
        self.service = service
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True, name="BackendWorker")
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive() and not self.stop_event.is_set()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            runtime = self.service.get_runtime_snapshot()
            if runtime is None:
                time.sleep(0.02)
                continue

            try:
                chunk = runtime.source.next_chunk()
            except Exception:
                time.sleep(0.05)
                continue

            if chunk.size == 0:
                continue

            if chunk.ndim != 2 or chunk.shape[1] != runtime.n_channels:
                with self.service.lock:
                    self.service.metrics.dropped_samples += int(chunk.shape[0]) if chunk.ndim == 2 else 0
                continue

            raw_in = chunk.T.astype(np.float32, copy=False)
            raw_proc, preproc_chunk = runtime.preproc.process(raw_in)

            with self.service.lock:
                if self.service.runtime is not runtime:
                    continue
                runtime.raw_buffer.append(raw_proc)
                runtime.preproc_buffer.append(preproc_chunk)

                latest = runtime.preproc_buffer.latest_index
                if runtime.next_window_end is None and latest >= runtime.window_samples:
                    runtime.next_window_end = latest

            while not self.stop_event.is_set():
                with self.service.lock:
                    if self.service.runtime is not runtime:
                        break
                    if runtime.next_window_end is None:
                        break
                    latest_idx = runtime.preproc_buffer.latest_index
                    if latest_idx < runtime.next_window_end:
                        break

                    end_idx = runtime.next_window_end
                    start_idx = end_idx - runtime.window_samples
                    x = runtime.preproc_buffer.read_range(start_idx, end_idx).copy()
                    runtime.next_window_end += runtime.hop_samples

                self.service.process_window(runtime, x, end_idx)

            sleep_ms = self.service.config.worker_sleep_ms
            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)


class BackendService:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config = PipelineConfig()
        self.runtime: Runtime | None = None
        self.metrics = Metrics()
        self.history = History()

        self.worker = BackendWorker(self)

        self.base_model: MockBaseModel | RealModel | None = None
        self.ttt_model: MockTTTModel | RealTTTModel | None = None
        self.model_mode = "mock"

        self.calibration_remaining_windows = 0
        self.ttt_frozen = False
        self.bad_ratio_streak = 0
        self.last_good_snapshot: object | None = None

    def connect_stream(self, request: StreamConnectRequest) -> tuple[int, int, list[str]]:
        source = self._build_source(request)
        info = source.connect()

        fs_hz = info.fs_hz
        n_channels = info.n_channels
        ch_names = info.ch_names or [f"Ch{i + 1:02d}" for i in range(n_channels)]

        preproc = StreamingPreprocessor(fs_hz, n_channels, self.config.preproc)
        canonical_fs = preproc.output_fs_hz

        capacity = int(round(request.buffer_seconds * canonical_fs))
        capacity = max(capacity, int(canonical_fs))

        window_samples = int(round(self.config.window_seconds * canonical_fs))
        hop_samples = max(1, int(round(self.config.hop_seconds * canonical_fs)))

        runtime = Runtime(
            source_name=request.source,
            source=source,
            stream_info=info,
            fs_hz=canonical_fs,
            n_channels=n_channels,
            ch_names=ch_names,
            raw_buffer=RingBuffer(n_channels=n_channels, capacity=capacity),
            preproc_buffer=RingBuffer(n_channels=n_channels, capacity=capacity),
            preproc=preproc,
            base_stitcher=ReconStitcher(
                n_channels=n_channels,
                capacity=capacity,
                window_samples=window_samples,
                valid_wsum_threshold=self.config.viz.valid_wsum_threshold,
            ),
            ttt_stitcher=ReconStitcher(
                n_channels=n_channels,
                capacity=capacity,
                window_samples=window_samples,
                valid_wsum_threshold=self.config.viz.valid_wsum_threshold,
            ),
            window_samples=window_samples,
            hop_samples=hop_samples,
            next_window_end=None,
        )

        with self.lock:
            self.runtime = runtime
            self.metrics = Metrics(device=self.metrics.device)
            self.history = History()
            self._init_models_locked(runtime.n_channels)
            self._restart_calibration_locked(reset_model=True)

        return canonical_fs, n_channels, ch_names

    def apply_config(self, request: ConfigRequest) -> None:
        with self.lock:
            new_config = merge_pipeline_config(self.config, request)
            self.config = new_config

            if self.runtime is not None:
                self._rebuild_runtime_locked(self.runtime)
            else:
                self._init_models_locked(n_channels=22)

    def start_worker(self) -> bool:
        self.worker.start()
        return self.worker.is_running()

    def stop_worker(self) -> bool:
        self.worker.stop()
        return self.worker.is_running()

    def recalibrate(self, request: RecalibrateRequest) -> str:
        with self.lock:
            if self.ttt_model is None:
                raise RuntimeError("TTT model not initialized")
            if request.mode == "reset_and_calibrate":
                self.ttt_model.reset()
            self._restart_calibration_locked(reset_model=False)
            self.metrics.ttt_phase = "calibrating"
            return self.metrics.ttt_phase

    def health(self) -> dict:
        with self.lock:
            source_name = self.runtime.source_name if self.runtime is not None else None
            return {
                "status": "ok",
                "worker_running": self.worker.is_running(),
                "source": source_name,
                "model_mode": self.model_mode,
                "device": self.metrics.device,
            }

    def get_runtime_snapshot(self) -> Runtime | None:
        with self.lock:
            return self.runtime

    def process_window(self, runtime: Runtime, x: np.ndarray, end_idx: int) -> None:
        if self.base_model is None or self.ttt_model is None:
            return

        x = x.astype(np.float32, copy=False)
        x_hat_base, base_info = self.base_model.reconstruct(x)

        with self.lock:
            cfg = self.config
            windows_seen_next = self.metrics.windows_seen + 1
            do_ttt_update = self._should_update_ttt_locked(cfg, windows_seen_next)
            ttt_frozen = self.ttt_frozen

        if do_ttt_update and not ttt_frozen:
            self.ttt_model.update(
                x,
                steps=cfg.ttt.steps_per_window,
                lr=cfg.ttt.lr,
                grad_clip=cfg.ttt.grad_clip,
            )

        x_hat_ttt, ttt_info = self.ttt_model.reconstruct(x)

        loss_base = float(base_info.get("loss", math.nan))
        loss_ttt = float(ttt_info.get("loss", math.nan))
        ratio = float(loss_ttt / (loss_base + 1e-6)) if math.isfinite(loss_base) else math.nan

        with self.lock:
            if self.runtime is not runtime:
                return

            runtime.base_stitcher.add_window(x_hat_base.astype(np.float32, copy=False), end_idx=end_idx)
            runtime.ttt_stitcher.add_window(x_hat_ttt.astype(np.float32, copy=False), end_idx=end_idx)

            self.metrics.windows_seen += 1
            self.metrics.loss_base_last = loss_base
            self.metrics.loss_ttt_last = loss_ttt
            self.metrics.ratio_last = ratio
            self.metrics.latency_ms_base_last = float(base_info.get("latency_ms", math.nan))
            self.metrics.latency_ms_ttt_last = float(ttt_info.get("latency_ms", math.nan))

            if math.isnan(self.metrics.ratio_ema):
                self.metrics.ratio_ema = ratio
            else:
                self.metrics.ratio_ema = 0.2 * ratio + 0.8 * self.metrics.ratio_ema

            self.history.timestamps.append(time.time())
            self.history.loss_base.append(loss_base)
            self.history.loss_ttt.append(loss_ttt)
            self.history.ratio.append(ratio)

            if self.calibration_remaining_windows > 0:
                self.calibration_remaining_windows -= 1
            self.metrics.ttt_phase = "calibrating" if self.calibration_remaining_windows > 0 else "frozen"

            self._maybe_rollback_locked(ratio)

    def get_state(
        self,
        channels: str | None,
        seconds: float | None,
        decimate: int | None,
    ) -> dict:
        with self.lock:
            runtime = self.runtime
            cfg = self.config
            metrics = _copy_metrics(self.metrics)
            history = {
                "timestamps": list(self.history.timestamps),
                "loss_base": list(self.history.loss_base),
                "loss_ttt": list(self.history.loss_ttt),
                "ratio": list(self.history.ratio),
            }

        if runtime is None:
            return {
                "timestamp": time.time(),
                "fs_hz": 0,
                "channels": [],
                "applied": {"seconds": 0.0, "decimate": 1, "tail_trim_seconds": cfg.tail_trim_seconds()},
                "signals": {"raw_aligned": [], "preproc": [], "recon_base": [], "recon_ttt": []},
                "metrics": _metrics_payload(metrics),
                "viz": {
                    "raw_plot_delay_samples": cfg.viz.raw_plot_delay_samples,
                    "valid_wsum_threshold": cfg.viz.valid_wsum_threshold,
                },
                "history": history,
            }

        selected_indices, selected_names = self._select_channels(runtime.ch_names, channels, cfg.viz.max_channels)

        fs_hz = runtime.fs_hz
        requested_seconds = cfg.viz.state_seconds if seconds is None else float(seconds)
        applied_seconds = min(max(1.0, requested_seconds), cfg.viz.max_seconds)

        requested_decimate = cfg.viz.decimate if decimate is None else int(decimate)
        applied_decimate = min(max(1, requested_decimate), 10)

        n_samples = int(round(applied_seconds * fs_hz))
        if n_samples <= 0:
            n_samples = fs_hz

        points = int(math.ceil(n_samples / applied_decimate))
        if points > cfg.viz.max_points_per_channel:
            applied_decimate = int(math.ceil(n_samples / cfg.viz.max_points_per_channel))
            applied_decimate = min(max(applied_decimate, 1), 10)
            points = int(math.ceil(n_samples / applied_decimate))
        if points > cfg.viz.max_points_per_channel:
            n_samples = int(cfg.viz.max_points_per_channel * applied_decimate)
            applied_seconds = n_samples / fs_hz

        tail_trim_samples = int(round(cfg.tail_trim_seconds() * fs_hz))
        delay = cfg.viz.raw_plot_delay_samples

        with self.lock:
            latest = runtime.preproc_buffer.latest_index
            preproc = runtime.preproc_buffer.read_range(latest - n_samples, latest)
            raw = runtime.raw_buffer.read_range(latest - n_samples - delay, latest - delay)
            recon_base = runtime.base_stitcher.extract_range(
                latest - n_samples,
                latest,
                tail_trim_samples=tail_trim_samples,
            )
            recon_ttt = runtime.ttt_stitcher.extract_range(
                latest - n_samples,
                latest,
                tail_trim_samples=tail_trim_samples,
            )

        preproc = _pad_left(preproc, n_samples)
        raw = _pad_left(raw, n_samples)
        recon_base = _pad_left(recon_base, n_samples)
        recon_ttt = _pad_left(recon_ttt, n_samples)

        preproc = preproc[selected_indices, ::applied_decimate]
        raw = raw[selected_indices, ::applied_decimate]
        recon_base = recon_base[selected_indices, ::applied_decimate]
        recon_ttt = recon_ttt[selected_indices, ::applied_decimate]

        return {
            "timestamp": time.time(),
            "fs_hz": fs_hz,
            "channels": selected_names,
            "applied": {
                "seconds": applied_seconds,
                "decimate": applied_decimate,
                "tail_trim_seconds": cfg.tail_trim_seconds(),
            },
            "signals": {
                "raw_aligned": raw.astype(float).tolist(),
                "preproc": preproc.astype(float).tolist(),
                "recon_base": recon_base.astype(float).tolist(),
                "recon_ttt": recon_ttt.astype(float).tolist(),
            },
            "metrics": {
                "windows_seen": metrics.windows_seen,
                "ttt_phase": metrics.ttt_phase,
                "loss_base_last": metrics.loss_base_last,
                "loss_ttt_last": metrics.loss_ttt_last,
                "ratio_last": metrics.ratio_last,
                "ratio_ema": metrics.ratio_ema,
                "latency_ms_base_last": metrics.latency_ms_base_last,
                "latency_ms_ttt_last": metrics.latency_ms_ttt_last,
                "dropped_samples": metrics.dropped_samples,
            },
            "viz": {
                "raw_plot_delay_samples": cfg.viz.raw_plot_delay_samples,
                "valid_wsum_threshold": cfg.viz.valid_wsum_threshold,
            },
            "preproc": {
                "notch_hz": cfg.preproc.notch_hz,
                "bandpass_hz": list(cfg.preproc.bandpass_hz) if cfg.preproc.bandpass_hz is not None else None,
                "reref": cfg.preproc.reref,
                "resample_hz": cfg.preproc.resample_hz,
                "effective_fs_hz": fs_hz,
            },
            "history": history,
        }

    def _build_source(self, request: StreamConnectRequest) -> StreamSource:
        if request.source == "synth":
            return SynthSource(request.synth)
        if request.source == "replay":
            return ReplaySource(request.replay)
        return LSLSource(request.lsl, chunk_samples=request.synth.chunk_samples)

    def _init_models_locked(self, n_channels: int) -> None:
        mode = self.config.model.mode
        self.model_mode = mode

        if mode == "mock":
            self.base_model = MockBaseModel(n_channels=n_channels)
            self.ttt_model = MockTTTModel(n_channels=n_channels)
            self.metrics.device = "cpu"
            self.last_good_snapshot = self.ttt_model.snapshot()
            return

        real_base = RealModel()
        real_ttt = RealTTTModel()
        if real_base.torch is None:
            raise RuntimeError("Real model mode requested but torch is unavailable")
        self.base_model = real_base
        self.ttt_model = real_ttt
        self.metrics.device = real_base.device
        self.last_good_snapshot = self.ttt_model.snapshot()

    def _restart_calibration_locked(self, reset_model: bool) -> None:
        if self.runtime is None or self.ttt_model is None:
            return
        if reset_model:
            self.ttt_model.reset()
        self.ttt_frozen = False
        self.bad_ratio_streak = 0
        self.calibration_remaining_windows = int(
            math.ceil(self.config.ttt.calibration_seconds / max(self.config.hop_seconds, 1e-6))
        )
        self.metrics.ttt_phase = "calibrating" if self.calibration_remaining_windows > 0 else "frozen"
        self.last_good_snapshot = self.ttt_model.snapshot()

    def _rebuild_runtime_locked(self, runtime: Runtime) -> None:
        preproc = StreamingPreprocessor(runtime.stream_info.fs_hz, runtime.n_channels, self.config.preproc)
        fs_hz = preproc.output_fs_hz
        capacity = runtime.raw_buffer.capacity
        if fs_hz != runtime.fs_hz:
            capacity = int(round((runtime.raw_buffer.capacity / runtime.fs_hz) * fs_hz))
            capacity = max(capacity, fs_hz)

        window_samples = int(round(self.config.window_seconds * fs_hz))
        hop_samples = max(1, int(round(self.config.hop_seconds * fs_hz)))

        self.runtime = Runtime(
            source_name=runtime.source_name,
            source=runtime.source,
            stream_info=runtime.stream_info,
            fs_hz=fs_hz,
            n_channels=runtime.n_channels,
            ch_names=runtime.ch_names,
            raw_buffer=RingBuffer(runtime.n_channels, capacity),
            preproc_buffer=RingBuffer(runtime.n_channels, capacity),
            preproc=preproc,
            base_stitcher=ReconStitcher(
                n_channels=runtime.n_channels,
                capacity=capacity,
                window_samples=window_samples,
                valid_wsum_threshold=self.config.viz.valid_wsum_threshold,
            ),
            ttt_stitcher=ReconStitcher(
                n_channels=runtime.n_channels,
                capacity=capacity,
                window_samples=window_samples,
                valid_wsum_threshold=self.config.viz.valid_wsum_threshold,
            ),
            window_samples=window_samples,
            hop_samples=hop_samples,
            next_window_end=None,
        )

        self.metrics = Metrics(device=self.metrics.device)
        self.history = History()
        self._init_models_locked(runtime.n_channels)
        self._restart_calibration_locked(reset_model=True)

    def _should_update_ttt_locked(self, cfg: PipelineConfig, windows_seen_next: int) -> bool:
        if not cfg.ttt.enabled or self.ttt_frozen:
            return False
        if self.calibration_remaining_windows > 0:
            return cfg.ttt.steps_per_window > 0

        interval = cfg.ttt.maintenance_interval_windows
        if interval <= 0:
            return False
        return windows_seen_next % interval == 0

    def _maybe_rollback_locked(self, ratio: float) -> None:
        if math.isnan(ratio):
            return
        if ratio <= 1.0:
            self.bad_ratio_streak = 0
            if self.ttt_model is not None:
                self.last_good_snapshot = self.ttt_model.snapshot()
            return

        if ratio > 1.05:
            self.bad_ratio_streak += 1
        else:
            self.bad_ratio_streak = 0

        if self.bad_ratio_streak >= 5 and self.last_good_snapshot is not None and self.ttt_model is not None:
            self.ttt_model.restore(self.last_good_snapshot)
            self.ttt_frozen = True
            self.metrics.ttt_phase = "frozen"

    @staticmethod
    def _select_channels(
        ch_names: list[str],
        channels: str | None,
        max_channels: int,
    ) -> tuple[list[int], list[str]]:
        if channels is None or channels.strip() == "":
            selected = ch_names[: min(3, len(ch_names))]
        else:
            requested = [c.strip() for c in channels.split(",") if c.strip()]
            selected = [c for c in requested if c in ch_names]
            if not selected:
                selected = ch_names[: min(3, len(ch_names))]

        selected = selected[:max_channels]
        idxs = [ch_names.index(name) for name in selected]
        return idxs, selected


def _pad_left(arr: np.ndarray, target_samples: int) -> np.ndarray:
    if arr.shape[1] >= target_samples:
        return arr[:, -target_samples:]
    out = np.full((arr.shape[0], target_samples), np.nan, dtype=np.float32)
    if arr.shape[1] == 0:
        return out
    out[:, -arr.shape[1] :] = arr
    return out


def _copy_metrics(src: Metrics) -> Metrics:
    return Metrics(
        windows_seen=src.windows_seen,
        ttt_phase=src.ttt_phase,
        loss_base_last=src.loss_base_last,
        loss_ttt_last=src.loss_ttt_last,
        ratio_last=src.ratio_last,
        ratio_ema=src.ratio_ema,
        latency_ms_base_last=src.latency_ms_base_last,
        latency_ms_ttt_last=src.latency_ms_ttt_last,
        dropped_samples=src.dropped_samples,
        device=src.device,
    )


def _metrics_payload(metrics: Metrics) -> dict[str, float | int | str]:
    return {
        "windows_seen": metrics.windows_seen,
        "ttt_phase": metrics.ttt_phase,
        "loss_base_last": metrics.loss_base_last,
        "loss_ttt_last": metrics.loss_ttt_last,
        "ratio_last": metrics.ratio_last,
        "ratio_ema": metrics.ratio_ema,
        "latency_ms_base_last": metrics.latency_ms_base_last,
        "latency_ms_ttt_last": metrics.latency_ms_ttt_last,
        "dropped_samples": metrics.dropped_samples,
    }
