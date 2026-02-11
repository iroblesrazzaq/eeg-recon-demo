from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class LSLConfig(BaseModel):
    name: str | None = None
    type: str | None = "EEG"


class ReplayConfig(BaseModel):
    path: str = "data/sample_data.npz"
    chunk_samples: int = Field(default=25, ge=1, le=2000)


class SynthConfig(BaseModel):
    fs_hz: int = Field(default=250, ge=32, le=4000)
    n_channels: int = Field(default=22, ge=1, le=256)
    chunk_samples: int = Field(default=25, ge=1, le=2000)


class StreamConnectRequest(BaseModel):
    source: Literal["lsl", "replay", "synth"] = "synth"
    buffer_seconds: float = Field(default=20.0, ge=2.0, le=120.0)
    lsl: LSLConfig = Field(default_factory=LSLConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    synth: SynthConfig = Field(default_factory=SynthConfig)


class StreamConnectResponse(BaseModel):
    connected: bool
    fs_hz: int
    n_channels: int
    ch_names: list[str]


class PreprocConfig(BaseModel):
    notch_hz: float | None = Field(default=60.0, ge=0.0, le=1000.0)
    bandpass_hz: tuple[float, float] | None = (1.0, 40.0)
    reref: Literal["none", "car"] = "car"
    resample_hz: int | None = Field(default=None, ge=32, le=4000)

    @model_validator(mode="after")
    def _validate_bandpass(self) -> "PreprocConfig":
        if self.bandpass_hz is not None:
            low, high = self.bandpass_hz
            if low <= 0 or high <= 0 or high <= low:
                raise ValueError("bandpass_hz must satisfy 0 < low < high")
        return self


class VizConfig(BaseModel):
    state_seconds: float = Field(default=10.0, ge=1.0, le=20.0)
    decimate: int = Field(default=4, ge=1, le=10)
    raw_plot_delay_samples: int = Field(default=18, ge=0, le=1000)
    tail_trim_seconds: float | None = Field(default=None, ge=0.0, le=30.0)
    valid_wsum_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    max_channels: int = Field(default=6, ge=1, le=32)
    max_points_per_channel: int = Field(default=2000, ge=100, le=20000)
    max_seconds: float = Field(default=20.0, ge=1.0, le=120.0)


class ModelConfig(BaseModel):
    mode: Literal["mock", "real"] = "mock"


class TTTConfig(BaseModel):
    enabled: bool = True
    calibration_seconds: float = Field(default=20.0, ge=0.0, le=600.0)
    steps_per_window: int = Field(default=1, ge=0, le=100)
    maintenance_interval_windows: int = Field(default=0, ge=0, le=10000)
    lr: float = Field(default=2e-4, ge=1e-8, le=1.0)
    grad_clip: float = Field(default=1.0, ge=0.0, le=100.0)


class PipelineConfig(BaseModel):
    window_seconds: float = Field(default=4.0, ge=0.5, le=30.0)
    hop_seconds: float = Field(default=0.5, ge=0.05, le=10.0)
    preproc: PreprocConfig = Field(default_factory=PreprocConfig)
    viz: VizConfig = Field(default_factory=VizConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    ttt: TTTConfig = Field(default_factory=TTTConfig)
    worker_sleep_ms: int = Field(default=0, ge=0, le=2000)

    @model_validator(mode="after")
    def _validate_window_hop(self) -> "PipelineConfig":
        if self.hop_seconds > self.window_seconds:
            raise ValueError("hop_seconds must be <= window_seconds")
        return self

    def tail_trim_seconds(self) -> float:
        if self.viz.tail_trim_seconds is not None:
            return self.viz.tail_trim_seconds
        return self.window_seconds / 2.0


class PreprocConfigPatch(BaseModel):
    notch_hz: float | None = Field(default=None, ge=0.0, le=1000.0)
    bandpass_hz: tuple[float, float] | None = None
    reref: Literal["none", "car"] | None = None
    resample_hz: int | None = Field(default=None, ge=32, le=4000)


class VizConfigPatch(BaseModel):
    state_seconds: float | None = Field(default=None, ge=1.0, le=20.0)
    decimate: int | None = Field(default=None, ge=1, le=10)
    raw_plot_delay_samples: int | None = Field(default=None, ge=0, le=1000)
    tail_trim_seconds: float | None = Field(default=None, ge=0.0, le=30.0)
    valid_wsum_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ModelConfigPatch(BaseModel):
    mode: Literal["mock", "real"] | None = None


class TTTConfigPatch(BaseModel):
    enabled: bool | None = None
    calibration_seconds: float | None = Field(default=None, ge=0.0, le=600.0)
    steps_per_window: int | None = Field(default=None, ge=0, le=100)
    maintenance_interval_windows: int | None = Field(default=None, ge=0, le=10000)
    lr: float | None = Field(default=None, ge=1e-8, le=1.0)
    grad_clip: float | None = Field(default=None, ge=0.0, le=100.0)


class ConfigRequest(BaseModel):
    window_seconds: float | None = Field(default=None, ge=0.5, le=30.0)
    hop_seconds: float | None = Field(default=None, ge=0.05, le=10.0)
    preproc: PreprocConfigPatch | None = None
    viz: VizConfigPatch | None = None
    model: ModelConfigPatch | None = None
    ttt: TTTConfigPatch | None = None


class ConfigResponse(BaseModel):
    ok: bool


class StartStopResponse(BaseModel):
    running: bool


class RecalibrateRequest(BaseModel):
    mode: Literal["reset_and_calibrate", "calibrate_only"]


class RecalibrateResponse(BaseModel):
    ok: bool
    ttt_phase: Literal["calibrating", "frozen"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    worker_running: bool
    source: str | None
    model_mode: Literal["mock", "real"]
    device: str


def merge_pipeline_config(current: PipelineConfig, patch: ConfigRequest) -> PipelineConfig:
    current_dict = current.model_dump()
    patch_dict = patch.model_dump(exclude_none=True)
    merged = _deep_merge(current_dict, patch_dict)
    return PipelineConfig.model_validate(merged)


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
