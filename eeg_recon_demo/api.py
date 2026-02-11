from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from eeg_recon_demo.backend import BackendService
from eeg_recon_demo.config import (
    ConfigRequest,
    ConfigResponse,
    HealthResponse,
    RecalibrateRequest,
    RecalibrateResponse,
    StartStopResponse,
    StreamConnectRequest,
    StreamConnectResponse,
)


class NaNJSONResponse(JSONResponse):
    def render(self, content: object) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=True,
            separators=(",", ":"),
        ).encode("utf-8")


def _bootstrap_from_env(service: BackendService) -> None:
    config_payload: dict = {}
    model_mode = os.getenv("EEG_MODEL_MODE")
    if model_mode in {"mock", "real"}:
        config_payload["model"] = {"mode": model_mode}

    preproc_payload: dict = {}
    preproc_notch = os.getenv("EEG_PREPROC_NOTCH_HZ")
    if preproc_notch is not None:
        preproc_payload["notch_hz"] = float(preproc_notch)

    bp_low = os.getenv("EEG_PREPROC_BANDPASS_LOW")
    bp_high = os.getenv("EEG_PREPROC_BANDPASS_HIGH")
    if bp_low is not None and bp_high is not None:
        preproc_payload["bandpass_hz"] = (float(bp_low), float(bp_high))

    preproc_resample = os.getenv("EEG_PREPROC_RESAMPLE_HZ")
    if preproc_resample is not None:
        preproc_payload["resample_hz"] = int(preproc_resample)

    preproc_reref = os.getenv("EEG_PREPROC_REREF")
    if preproc_reref in {"none", "car"}:
        preproc_payload["reref"] = preproc_reref

    if preproc_payload:
        config_payload["preproc"] = preproc_payload

    if config_payload:
        service.apply_config(ConfigRequest.model_validate(config_payload))

    source = os.getenv("EEG_AUTO_CONNECT_SOURCE")
    if source in {"synth", "replay", "lsl"}:
        connect_payload: dict = {"source": source, "buffer_seconds": 20}
        if source == "replay":
            connect_payload["replay"] = {
                "path": os.getenv("EEG_REPLAY_PATH", "data/sample_data.npz"),
                "chunk_samples": int(os.getenv("EEG_REPLAY_CHUNK_SAMPLES", "25")),
            }
        elif source == "synth":
            connect_payload["synth"] = {
                "fs_hz": int(os.getenv("EEG_SYNTH_FS_HZ", "250")),
                "n_channels": int(os.getenv("EEG_SYNTH_N_CHANNELS", "22")),
                "chunk_samples": int(os.getenv("EEG_SYNTH_CHUNK_SAMPLES", "10")),
            }
        service.connect_stream(StreamConnectRequest.model_validate(connect_payload))

    auto_start = os.getenv("EEG_AUTO_START", "0").lower() in {"1", "true", "yes"}
    if auto_start:
        service.start_worker()


def create_app() -> FastAPI:
    service = BackendService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service
        _bootstrap_from_env(service)
        try:
            yield
        finally:
            service.stop_worker()

    app = FastAPI(default_response_class=NaNJSONResponse, lifespan=lifespan)
    app.state.service = service

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse.model_validate(service.health())

    @app.post("/stream/connect", response_model=StreamConnectResponse)
    def stream_connect(request: StreamConnectRequest) -> StreamConnectResponse:
        try:
            fs_hz, n_channels, ch_names = service.connect_stream(request)
            return StreamConnectResponse(
                connected=True,
                fs_hz=fs_hz,
                n_channels=n_channels,
                ch_names=ch_names,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/config", response_model=ConfigResponse)
    def config(request: ConfigRequest) -> ConfigResponse:
        try:
            service.apply_config(request)
            return ConfigResponse(ok=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/control/start", response_model=StartStopResponse)
    def control_start() -> StartStopResponse:
        running = service.start_worker()
        return StartStopResponse(running=running)

    @app.post("/control/stop", response_model=StartStopResponse)
    def control_stop() -> StartStopResponse:
        running = service.stop_worker()
        return StartStopResponse(running=running)

    @app.post("/control/recalibrate", response_model=RecalibrateResponse)
    def control_recalibrate(request: RecalibrateRequest) -> RecalibrateResponse:
        try:
            phase = service.recalibrate(request)
            return RecalibrateResponse(ok=True, ttt_phase=phase)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/state")
    def state(
        channels: str | None = Query(default=None),
        seconds: float | None = Query(default=None),
        decimate: int | None = Query(default=None),
    ) -> dict:
        try:
            return service.get_state(channels=channels, seconds=seconds, decimate=decimate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
