from __future__ import annotations

import math

import numpy as np

from eeg_recon_demo.config import PreprocConfig


class StreamingPreprocessor:
    """Causal streaming preprocessing with SciPy path and deterministic fallback path."""

    def __init__(self, fs_hz: int, n_channels: int, config: PreprocConfig) -> None:
        self.input_fs_hz = int(fs_hz)
        self.n_channels = int(n_channels)
        self.config = config

        self.output_fs_hz = (
            int(config.resample_hz) if config.resample_hz is not None else self.input_fs_hz
        )

        self._use_scipy = False
        self._scipy_lfilter = None
        self._scipy_resample_poly = None

        self.notch_ba: tuple[np.ndarray, np.ndarray] | None = None
        self.bandpass_ba: tuple[np.ndarray, np.ndarray] | None = None
        self.notch_zi: np.ndarray | None = None
        self.bandpass_zi: np.ndarray | None = None

        self._fallback_notch_state = np.zeros((self.n_channels, 2), dtype=np.float32)
        self._fallback_band_state = np.zeros((self.n_channels, 2), dtype=np.float32)

        self._hp_prev_x = np.zeros((self.n_channels,), dtype=np.float32)
        self._hp_prev_y = np.zeros((self.n_channels,), dtype=np.float32)
        self._lp_prev_y = np.zeros((self.n_channels,), dtype=np.float32)

        self._sample_counter = 0

        self._init_filter_state()

    def _init_filter_state(self) -> None:
        try:
            from scipy.signal import butter, iirnotch, lfilter, lfilter_zi, resample_poly

            self._use_scipy = True
            self._scipy_lfilter = lfilter
            self._scipy_resample_poly = resample_poly

            if self.config.notch_hz is not None and 0 < self.config.notch_hz < (self.input_fs_hz / 2.0):
                b, a = iirnotch(w0=self.config.notch_hz / (self.input_fs_hz / 2.0), Q=30.0)
                self.notch_ba = (b.astype(np.float64), a.astype(np.float64))
                zi_1d = lfilter_zi(b, a).astype(np.float32)
                self.notch_zi = np.tile(zi_1d[None, :], (self.n_channels, 1)).astype(np.float32)

            if self.config.bandpass_hz is not None:
                low, high = self.config.bandpass_hz
                nyq = self.input_fs_hz / 2.0
                high = min(high, nyq * 0.98)
                low = max(low, 1e-3)
                if high <= low:
                    high = min(nyq * 0.98, low + 1.0)
                # Very low lower-cutoffs (e.g., 0.1 Hz @ 250 Hz fs) can be numerically
                # unstable with higher-order direct-form IIR initialization.
                order = 2 if low < 0.5 else 4
                b, a = butter(order, [low / nyq, high / nyq], btype="bandpass")
                self.bandpass_ba = (b.astype(np.float64), a.astype(np.float64))
                zi_1d = lfilter_zi(b, a).astype(np.float32)
                self.bandpass_zi = np.tile(zi_1d[None, :], (self.n_channels, 1)).astype(np.float32)
            return
        except Exception:
            self._use_scipy = False

        if self.config.notch_hz is not None and 0 < self.config.notch_hz < (self.input_fs_hz / 2.0):
            self.notch_ba = _design_notch(self.config.notch_hz, self.input_fs_hz)
        if self.config.bandpass_hz is not None:
            low, high = self.config.bandpass_hz
            low = max(1e-3, low)
            high = min(high, (self.input_fs_hz / 2.0) * 0.98)
            if high > low:
                self.bandpass_ba = _design_bandpass(low, high, self.input_fs_hz)

    def process(self, chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Process chunk shaped (channels, samples). Returns (raw_aligned, preproc)."""
        if chunk.ndim != 2:
            raise ValueError("chunk must be 2D")
        if chunk.shape[0] != self.n_channels:
            raise ValueError("channel mismatch")

        raw = np.asarray(chunk, dtype=np.float32)
        x = raw

        if self._use_scipy:
            if self.notch_ba is not None and self.notch_zi is not None:
                assert self._scipy_lfilter is not None
                b, a = self.notch_ba
                x, self.notch_zi = self._scipy_lfilter(b, a, x, axis=1, zi=self.notch_zi)
                x = x.astype(np.float32, copy=False)

            if self.bandpass_ba is not None and self.bandpass_zi is not None:
                assert self._scipy_lfilter is not None
                b, a = self.bandpass_ba
                x, self.bandpass_zi = self._scipy_lfilter(b, a, x, axis=1, zi=self.bandpass_zi)
                x = x.astype(np.float32, copy=False)
        else:
            if self.notch_ba is not None:
                b, a = self.notch_ba
                x, self._fallback_notch_state = _biquad_filter_chunk(x, b, a, self._fallback_notch_state)
            if self.bandpass_ba is not None:
                b, a = self.bandpass_ba
                x, self._fallback_band_state = _biquad_filter_chunk(x, b, a, self._fallback_band_state)
            if self.bandpass_ba is None and self.config.bandpass_hz is not None:
                low, high = self.config.bandpass_hz
                x = self._fallback_rc_bandpass(x, low, high)

        if self.config.reref == "car" and self.n_channels > 1:
            x = x - np.mean(x, axis=0, keepdims=True, dtype=np.float32)

        if self.output_fs_hz != self.input_fs_hz:
            raw = self._resample(raw)
            x = self._resample(x)

        self._sample_counter += chunk.shape[1]
        return raw.astype(np.float32, copy=False), x.astype(np.float32, copy=False)

    def _fallback_rc_bandpass(self, x: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
        dt = 1.0 / self.input_fs_hz

        low_hz = max(1e-3, float(low_hz))
        high_hz = max(low_hz + 1e-3, float(high_hz))

        rc_hp = 1.0 / (2.0 * math.pi * low_hz)
        alpha_hp = rc_hp / (rc_hp + dt)

        rc_lp = 1.0 / (2.0 * math.pi * high_hz)
        alpha_lp = dt / (rc_lp + dt)

        y = np.empty_like(x, dtype=np.float32)
        for t in range(x.shape[1]):
            curr = x[:, t]
            hp = alpha_hp * (self._hp_prev_y + curr - self._hp_prev_x)
            self._hp_prev_x = curr
            self._hp_prev_y = hp

            lp = self._lp_prev_y + alpha_lp * (hp - self._lp_prev_y)
            self._lp_prev_y = lp
            y[:, t] = lp.astype(np.float32)
        return y

    def _resample(self, x: np.ndarray) -> np.ndarray:
        if self._use_scipy and self._scipy_resample_poly is not None:
            gcd = math.gcd(self.input_fs_hz, self.output_fs_hz)
            up = self.output_fs_hz // gcd
            down = self.input_fs_hz // gcd
            out = self._scipy_resample_poly(x, up=up, down=down, axis=1)
            return out.astype(np.float32, copy=False)

        n_in = x.shape[1]
        n_out = int(round(n_in * self.output_fs_hz / self.input_fs_hz))
        if n_out <= 1:
            return x[:, :1].astype(np.float32, copy=False)

        src = np.linspace(0.0, 1.0, n_in, endpoint=False, dtype=np.float32)
        dst = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float32)
        y = np.empty((x.shape[0], n_out), dtype=np.float32)
        for c in range(x.shape[0]):
            y[c] = np.interp(dst, src, x[c]).astype(np.float32)
        return y


def _design_notch(freq_hz: float, fs_hz: int, r: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * float(freq_hz) / float(fs_hz)
    c = math.cos(w0)
    b = np.array([1.0, -2.0 * c, 1.0], dtype=np.float32)
    a = np.array([1.0, -2.0 * r * c, r * r], dtype=np.float32)
    return b, a


def _design_bandpass(low_hz: float, high_hz: float, fs_hz: int) -> tuple[np.ndarray, np.ndarray]:
    center = math.sqrt(low_hz * high_hz)
    bw = max(high_hz - low_hz, 1e-3)
    q = center / bw
    w0 = 2.0 * math.pi * center / fs_hz
    alpha = math.sin(w0) / (2.0 * q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
    return b, a


def _biquad_filter_chunk(
    x: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.empty_like(x, dtype=np.float32)
    s = state.copy()

    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    a1, a2 = float(a[1]), float(a[2])

    for t in range(x.shape[1]):
        x_t = x[:, t]
        y_t = b0 * x_t + s[:, 0]
        s0 = b1 * x_t - a1 * y_t + s[:, 1]
        s1 = b2 * x_t - a2 * y_t
        s[:, 0] = s0.astype(np.float32)
        s[:, 1] = s1.astype(np.float32)
        y[:, t] = y_t.astype(np.float32)

    return y.astype(np.float32, copy=False), s.astype(np.float32, copy=False)
