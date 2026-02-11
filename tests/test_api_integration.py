import time

from fastapi.testclient import TestClient

from eeg_recon_demo.api import create_app


def _wait_for_windows(client: TestClient, min_windows: int, timeout_s: float = 8.0) -> dict:
    start = time.perf_counter()
    last = {}
    while time.perf_counter() - start < timeout_s:
        resp = client.get("/state")
        resp.raise_for_status()
        payload = resp.json()
        last = payload
        if payload.get("metrics", {}).get("windows_seen", 0) >= min_windows:
            return payload
        time.sleep(0.1)
    return last


def test_worker_api_contract_payload_caps_and_recalibration() -> None:
    app = create_app()
    client = TestClient(app)

    cfg = {
        "window_seconds": 1.0,
        "hop_seconds": 0.2,
        "viz": {
            "state_seconds": 10,
            "decimate": 1,
            "raw_plot_delay_samples": 18,
            "tail_trim_seconds": 0.5,
            "valid_wsum_threshold": 0.9,
        },
        "model": {"mode": "mock"},
        "ttt": {
            "enabled": True,
            "calibration_seconds": 2,
            "steps_per_window": 1,
            "maintenance_interval_windows": 0,
            "lr": 0.0002,
            "grad_clip": 1.0,
        },
    }
    assert client.post("/config", json=cfg).status_code == 200

    service = app.state.service
    service.config.worker_sleep_ms = 100

    connect_payload = {
        "source": "synth",
        "buffer_seconds": 20,
        "synth": {"fs_hz": 250, "n_channels": 22, "chunk_samples": 25},
    }
    r_connect = client.post("/stream/connect", json=connect_payload)
    assert r_connect.status_code == 200
    assert r_connect.json()["connected"] is True

    r_start = client.post("/control/start")
    assert r_start.status_code == 200
    assert r_start.json()["running"] is True

    state = _wait_for_windows(client, min_windows=3)
    metrics = state.get("metrics", {})
    assert metrics.get("windows_seen", 0) >= 3
    assert metrics.get("ratio_ema", 2.0) < 1.0

    t0 = time.perf_counter()
    state_resp = client.get("/state", params={"seconds": 100, "decimate": 1, "channels": ",".join([f"Ch{i:02d}" for i in range(1, 10)])})
    latency = time.perf_counter() - t0
    assert state_resp.status_code == 200
    assert latency < 0.2

    payload = state_resp.json()
    assert len(payload["channels"]) <= 6
    assert payload["applied"]["seconds"] <= 20
    assert payload["applied"]["decimate"] >= 1

    rec = client.post("/control/recalibrate", json={"mode": "reset_and_calibrate"})
    assert rec.status_code == 200
    assert rec.json()["ttt_phase"] == "calibrating"

    stop = client.post("/control/stop")
    assert stop.status_code == 200
    assert stop.json()["running"] is False
