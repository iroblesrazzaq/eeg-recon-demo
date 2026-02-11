from __future__ import annotations

import json
import time
from collections import deque
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = Request(url=url, data=data, method=method, headers=headers)
    with urlopen(req, timeout=2.0) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _init_history() -> None:
    if "history" in st.session_state:
        return
    st.session_state["history"] = {
        "timestamp": deque(maxlen=400),
        "loss_base": deque(maxlen=400),
        "loss_ttt": deque(maxlen=400),
        "ratio": deque(maxlen=400),
        "ratio_ema": deque(maxlen=400),
    }
    st.session_state["last_ts"] = None


def _record_history(state: dict[str, Any]) -> None:
    ts = state.get("timestamp")
    if ts is None or ts == st.session_state.get("last_ts"):
        return

    metrics = state.get("metrics", {})
    hist = st.session_state["history"]
    hist["timestamp"].append(float(ts))
    hist["loss_base"].append(_safe_float(metrics.get("loss_base_last")))
    hist["loss_ttt"].append(_safe_float(metrics.get("loss_ttt_last")))
    hist["ratio"].append(_safe_float(metrics.get("ratio_last")))
    hist["ratio_ema"].append(_safe_float(metrics.get("ratio_ema")))
    st.session_state["last_ts"] = ts


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def _line_chart(
    df: pd.DataFrame,
    fixed_axis: bool,
    y_min: float,
    y_max: float,
) -> None:
    if df.empty:
        return
    plot_df = df.reset_index().rename(columns={"index": "sample"}).melt(
        id_vars="sample",
        var_name="series",
        value_name="value",
    )
    y = alt.Y("value:Q", title="microvolts (uV)")
    if fixed_axis:
        y = alt.Y("value:Q", title="microvolts (uV)", scale=alt.Scale(domain=[y_min, y_max]))
    chart = (
        alt.Chart(plot_df)
        .mark_line()
        .encode(
            x=alt.X("sample:Q", title="sample"),
            y=y,
            color=alt.Color("series:N", title="series"),
        )
    )
    st.altair_chart(chart, use_container_width=True)


def _overlay_indices(
    channels: list[str],
    single_overlay: bool,
    overlay_channel_name: str,
    overlay_compare_count: int,
) -> list[int]:
    if len(channels) == 0:
        return []
    if single_overlay:
        if overlay_channel_name in channels:
            return [channels.index(overlay_channel_name)]
        return [0]
    return list(range(min(int(overlay_compare_count), len(channels))))


def main() -> None:
    st.set_page_config(page_title="EEG FM Live Recon", layout="wide")
    st.title("EEG FM Live Recon Dashboard")

    _init_history()

    with st.sidebar:
        backend_url = st.text_input("Backend URL", value="http://127.0.0.1:8000")
        poll_hz = st.slider("Poll Hz", min_value=1, max_value=30, value=12)
        channels_csv = st.text_input("Channels", value="Ch01")
        seconds = st.slider("Seconds", min_value=10, max_value=20, value=10)
        decimate = st.slider("Decimate", min_value=1, max_value=10, value=1)
        auto_refresh = st.checkbox("Auto refresh", value=True)
        fixed_signal_axis = st.checkbox("Fixed signal y-axis", value=False)
        signal_y_min = st.number_input("Signal y-min", value=-2.0, step=0.1)
        signal_y_max = st.number_input("Signal y-max", value=2.0, step=0.1)
        single_overlay = st.checkbox("Single-channel overlay", value=True)
        overlay_channel_name = st.text_input("Overlay channel", value="Ch01")
        overlay_compare_count = st.slider("Compare overlay channels", min_value=2, max_value=3, value=2)
        if signal_y_min >= signal_y_max:
            st.warning("Signal y-min must be < y-max. Using auto-swap.")
            signal_y_min, signal_y_max = signal_y_max - 0.1, signal_y_min + 0.1

        col1, col2 = st.columns(2)
        if col1.button("Connect Synth"):
            payload = {
                "source": "synth",
                "buffer_seconds": 20,
                "synth": {"fs_hz": 250, "n_channels": 22, "chunk_samples": 10},
            }
            try:
                _http_json("POST", f"{backend_url}/stream/connect", payload)
            except URLError as exc:
                st.error(f"Connect failed: {exc}")
        if col2.button("Connect Replay"):
            payload = {
                "source": "replay",
                "buffer_seconds": 20,
                "replay": {"path": "data/sample_data.npz", "chunk_samples": 25},
            }
            try:
                _http_json("POST", f"{backend_url}/stream/connect", payload)
            except URLError as exc:
                st.error(f"Connect failed: {exc}")

        col3, col4 = st.columns(2)
        if col3.button("Start"):
            try:
                _http_json("POST", f"{backend_url}/control/start")
            except URLError as exc:
                st.error(f"Start failed: {exc}")
        if col4.button("Stop"):
            try:
                _http_json("POST", f"{backend_url}/control/stop")
            except URLError as exc:
                st.error(f"Stop failed: {exc}")

        if st.button("Recalibrate"):
            try:
                _http_json(
                    "POST",
                    f"{backend_url}/control/recalibrate",
                    {"mode": "reset_and_calibrate"},
                )
            except URLError as exc:
                st.error(f"Recalibrate failed: {exc}")

        st.caption("Smooth mode tuning")
        smooth_hop = st.slider("Hop seconds", min_value=0.05, max_value=1.0, value=0.1, step=0.05)
        if st.button("Apply Smooth Config"):
            payload = {
                "hop_seconds": float(smooth_hop),
                "viz": {"decimate": 1, "state_seconds": float(seconds)},
            }
            try:
                _http_json("POST", f"{backend_url}/config", payload)
            except URLError as exc:
                st.error(f"Config failed: {exc}")

    state: dict[str, Any] | None = None
    try:
        query = urlencode(
            {
                "channels": channels_csv,
                "seconds": str(seconds),
                "decimate": str(decimate),
            }
        )
        state = _http_json("GET", f"{backend_url}/state?{query}")
    except Exception as exc:
        st.warning(f"Backend unreachable: {exc}")

    if state is None:
        return

    _record_history(state)

    metrics = state.get("metrics", {})

    k1, k2, k3, k4 = st.columns(4)
    loss_base_last = _safe_float(metrics.get("loss_base_last"))
    loss_ttt_last = _safe_float(metrics.get("loss_ttt_last"))
    latency_base = _safe_float(metrics.get("latency_ms_base_last"))
    latency_ttt = _safe_float(metrics.get("latency_ms_ttt_last"))
    k1.metric("loss_base_last", f"{loss_base_last:.3f}")
    k2.metric("loss_ttt_last", f"{loss_ttt_last:.3f}")
    k3.metric(
        "latency ms (base/ttt)",
        f"{latency_base:.1f} / {latency_ttt:.1f}",
    )
    k4.metric("ttt_phase", str(metrics.get("ttt_phase", "unknown")))
    st.caption(f"dropped_samples: {metrics.get('dropped_samples', 0)}")

    preproc_cfg = state.get("preproc", {})
    with st.expander("Preprocessing (read-only)", expanded=False):
        st.json(preproc_cfg)

    channels = state.get("channels", [])
    signals = state.get("signals", {})
    raw = np.asarray(signals.get("raw_aligned", []), dtype=np.float32)
    preproc = np.asarray(signals.get("preproc", []), dtype=np.float32)
    recon_base = np.asarray(signals.get("recon_base", []), dtype=np.float32)
    recon_ttt = np.asarray(signals.get("recon_ttt", []), dtype=np.float32)
    overlay_idxs = _overlay_indices(
        channels=channels,
        single_overlay=single_overlay,
        overlay_channel_name=overlay_channel_name,
        overlay_compare_count=overlay_compare_count,
    )

    effective_fixed_signal_axis = fixed_signal_axis
    if fixed_signal_axis:
        finite_values: list[np.ndarray] = []
        if raw.size > 0:
            finite_values.append(raw[np.isfinite(raw)])
        if preproc.size > 0:
            finite_values.append(preproc[np.isfinite(preproc)])
        if finite_values:
            stacked = np.concatenate(finite_values) if len(finite_values) > 1 else finite_values[0]
            if stacked.size > 0:
                data_min = float(np.min(stacked))
                data_max = float(np.max(stacked))
                if data_min < float(signal_y_min) or data_max > float(signal_y_max):
                    st.info(
                        "Signal values exceed fixed y-axis bounds. Using auto y-axis for visibility."
                    )
                    effective_fixed_signal_axis = False

    st.subheader("FM Overlay (Preproc vs Base FM vs TTT SSL)")
    st.caption("Signal units: microvolts (uV)")
    for i in overlay_idxs:
        ch = channels[i]
        if i >= preproc.shape[0]:
            continue
        df = pd.DataFrame(
            {
                "preproc": preproc[i],
                "recon_base": recon_base[i] if i < recon_base.shape[0] else np.nan,
                "recon_ttt": recon_ttt[i] if i < recon_ttt.shape[0] else np.nan,
            }
        )
        st.caption(ch)
        _line_chart(
            df,
            fixed_axis=effective_fixed_signal_axis,
            y_min=float(signal_y_min),
            y_max=float(signal_y_max),
        )

    st.subheader("Raw vs Preproc Overlay")
    for i in overlay_idxs:
        ch = channels[i]
        if i >= preproc.shape[0] or i >= raw.shape[0]:
            continue
        df = pd.DataFrame(
            {
                "raw_aligned": raw[i],
                "preproc": preproc[i],
            }
        )
        st.caption(ch)
        _line_chart(
            df,
            fixed_axis=effective_fixed_signal_axis,
            y_min=float(signal_y_min),
            y_max=float(signal_y_max),
        )

    st.subheader("Losses (Base FM vs TTT SSL)")
    hist = st.session_state["history"]
    if len(hist["timestamp"]) > 0:
        loss_df = pd.DataFrame(
            {
                "loss_base": list(hist["loss_base"]),
                "loss_ttt": list(hist["loss_ttt"]),
            }
        )
        st.line_chart(loss_df)

    if auto_refresh:
        time.sleep(1.0 / max(1, poll_hz))
        st.rerun()


if __name__ == "__main__":
    main()
