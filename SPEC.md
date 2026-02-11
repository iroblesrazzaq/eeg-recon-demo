# SPEC.md

# EEG FM Live Recon Dashboard - Spec

## Summary
A local, deployable demo that ingests a live EEG stream (LSL or replay), preprocesses it in real time, slices overlapping windows, runs reconstruction through an EEG foundation model **(base frozen)** and a **norm-only test-time self-supervised adaptation model (TTT)**, stitches outputs into continuous time series via weighted overlap-add, and visualizes everything in a Streamlit dashboard with live loss/latency telemetry.

Primary goal: a smooth, "production-flavored" demo that doesn't stutter, doesn't visually jump at boundaries, and clearly shows **TTT improving reconstruction loss**.

---

## Goals
1. Live EEG pipeline: **stream -> ring buffer -> preprocess -> window -> infer -> stitch -> visualize**.
2. Show side-by-side **Base recon vs TTT recon**, with clear **loss ratio** improvement.
3. Stable visuals: avoid "tail instability" and alignment artifacts.
4. Testing: strong manual test modes + robust automated tests (mocked model + synthetic stream).
5. Clean service boundary: FastAPI backend provides state; Streamlit only renders.

---

## Non-goals
- No claims about online classification accuracy (unless later adding labeled replay).
- No cloud deployment required.
- No requirement to implement true streaming KV-cache inference.

---

## Architecture

### Processes
- **Process A:** FastAPI backend
  - stream ingestion
  - preprocessing
  - windowing
  - base reconstruction inference
  - TTT updates (norm-only) + reconstruction inference
  - overlap-add stitching
  - metrics computation
  - `/state` API for UI consumption
- **Process B:** Streamlit UI
  - polls backend `/state`
  - renders plots + metrics

### Worker threading requirement (critical)
- Backend must run compute loop inside a **dedicated `threading.Thread`** (`BackendWorker`).
- FastAPI request handlers must remain responsive even during inference/TTT.
- `/state` must do minimal locking and should typically return in < 200ms.

*(Optional future improvement: move worker into a separate process with shared memory; not required for MVP.)*

---

## Defaults & Dynamic Initialization

### Defaults (used if metadata unavailable)
- `fs_hz`: 250
- `n_channels`: 22
- `buffer_seconds`: 20
- `window_seconds`: 4.0
- `hop_seconds`: 0.5
- `decimate`: 4
- `state_seconds`: 10

### Dynamic buffer initialization (required)
Buffers MUST be initialized dynamically from the stream's first chunk or metadata:
- Determine `fs_hz` and `n_channels` from:
  1) explicit stream metadata if available
  2) first received chunk shape + configured fallback `fs_hz`
- Channel names:
  - from stream if available
  - else `Ch01..ChNN`

---

## Data Sources

### Supported sources
1. **LSL** (`source="lsl"`)
   - connect via name/type filters
   - keep LSL dependency optional (import guarded)
2. **Replay** (`source="replay"`)
   - replay `.npz` file in real time (ship sample file in repo)
3. **Synth** (`source="synth"`)
   - signal generator for testing and demos

### Replay `.npz` format (required)
`.npz` contains:
- `data`: float32 array shape `(n_samples, n_channels)`  **(required)**
- `fs_hz`: int **(required)**
- `ch_names`: list[str] **(optional)**

Replay emits chunks at real-time pace derived from `fs_hz` and chunk size.

---

## Buffers & Timebase

### Timebase
Maintain a global monotonic `sample_counter` aligned to the canonical sampling rate (`fs_hz`) for post-preproc signal. Every appended sample increments the counter.

### Ring buffers (required)
All signals stored as `float32` numpy arrays in fixed-size ring buffers capacity `N = buffer_seconds * fs_hz`:

- `raw_buffer`: `(C, N)`
- `preproc_buffer`: `(C, N)`

### Reconstruction stitch buffers (required)
For each recon stream (base, ttt), store:
- `recon_sum_*`: `(C, N)`
- `recon_wsum_*`: `(N,)` or `(1, N)` (weights shared across channels)
Displayed recon: `recon = recon_sum / max(recon_wsum, eps)`.

---

## Preprocessing (SciPy)

### Requirements
Implement streaming-safe preprocessing using `scipy.signal`:
- notch filter (default 60 Hz, optional)
- bandpass filter (default 1-40 Hz)
- reref: common average reference ("car") optional
- optional resample (default: none)

### Filter type
Use causal IIR (Butterworth) for simplicity. This introduces phase delay.

### Visual alignment delay (required)
To make overlays visually clean:
- backend computes/sets `raw_plot_delay_samples` (configurable; default ~10-30 samples)
- `/state` returns `raw_aligned`, which is raw delayed for display:
  - `raw_aligned[t] = raw[t - raw_plot_delay_samples]` (i.e., show earlier raw segment)
- This is display-only; do NOT modify the stored raw buffer.

---

## Windowing & Inference

### Window extraction
Every `hop_seconds`:
- slice `x` from `preproc_buffer` over last `window_seconds`
- shape: `(C, T)` where `T = window_seconds * fs_hz`

### Inference streams
- **Base model**: frozen reconstruction
- **TTT model**: norm-only adaptation + reconstruction

### Loss
Compute per-window normalized MSE:
- `nmse = mse(x, x_hat) / (var(x) + eps)`
Track:
- `loss_base`
- `loss_ttt`
- `ratio = loss_ttt / (loss_base + eps)`

Maintain:
- rolling deque (timestamped)
- EMA (for smooth KPI)

---

## Reconstruction Continuity (Weighted Overlap-Add)

### Weighted overlap-add (required)
Compute Hann weights `w` length `T`.
For each window ending at global index `end_idx`:
- region indices: `[end_idx - T, end_idx)`
- `recon_sum[:, region] += x_hat * w`
- `recon_wsum[region] += w`

### Tail instability mitigation (critical)
Newest part of recon lacks future overlaps, causing "jumping" if plotted directly.

Backend MUST apply both:
1. **Tail trim (default)**:
   - `tail_trim_seconds = window_seconds / 2` (default)
   - When returning recon via `/state`, do not include newest `tail_trim_seconds` samples, or mark them invalid.
2. **Weight validity mask**:
   - define `wsum_max = max(w)`-normalized or theoretical max overlap (implementation-specific)
   - valid where `recon_wsum[t] >= valid_wsum_threshold * wsum_max`
   - default `valid_wsum_threshold = 0.9`
   - invalid samples returned as `NaN` to break plot lines cleanly

Base and TTT recon are stitched and masked independently.

---

## Test-Time Training (Norm-only)

### Parameter update set (required)
Update only normalization affine parameters:
- LayerNorm / GroupNorm: `gamma`, `beta` (or equivalent)
- Avoid updating BatchNorm running stats in MVP.

### Update schedule
- Calibration phase: first `calibration_seconds` (default 20s)
  - `steps_per_window = 1`
- Post-calibration:
  - `maintenance_interval_windows` (default 0 disabled)
  - if > 0: perform 1 step every N windows
- Safety:
  - grad clipping (default 1.0)
  - small LR (default 2e-4)
  - optional rollback:
    - if rolling ratio > 1.05 for 5 consecutive windows, revert to last good snapshot and freeze

### Manual recalibration (required)
Support `/control/recalibrate`:
- `reset_and_calibrate`: reset TTT params to base snapshot then re-enter calibration
- `calibrate_only`: keep params, just re-enable calibration updates

---

## Model Abstraction

### Interface
All models implement:
```python
reconstruct(x: np.ndarray) -> tuple[np.ndarray, dict]
```

- `x`: float32 `(C, T)`
- returns `x_hat`: float32 `(C, T)` and `info` dict containing at least:
  - `loss` (float)
  - optional timing fields

### Model modes
- `model.mode = "mock"`: deterministic recon outputs for testing
- `model.mode = "real"`: PyTorch FM hook

### Real model device selection (required)
Auto-select device:
1. CUDA if available
2. MPS if available
3. CPU fallback

Expose chosen device in metrics.

### Mock model behavior (required)
Mock must reliably show improvement:
- base recon: `x + noise(sigma_base)`
- ttt recon: `x + noise(sigma_ttt)` with `sigma_ttt < sigma_base`
- ensures `loss_ttt < loss_base` most of the time
- deterministic seeded RNG to stabilize tests

---

## Backend API (FastAPI)

### Endpoint: `GET /health`
Response includes status + device if model loaded:
```json
{
  "status": "ok",
  "worker_running": true,
  "source": "synth",
  "model_mode": "mock",
  "device": "cpu"
}
```

### Endpoint: `POST /stream/connect`
Connect to source; initializes buffers dynamically.
Request:
```json
{
  "source": "lsl|replay|synth",
  "buffer_seconds": 20,
  "lsl": {"name": "MyEEG", "type": "EEG"},
  "replay": {"path": "data/sample_data.npz", "chunk_samples": 25},
  "synth": {"fs_hz": 250, "n_channels": 22, "chunk_samples": 25}
}
```

Response:
```json
{"connected": true, "fs_hz": 250, "n_channels": 22, "ch_names": ["Ch01", "..."]}
```

### Endpoint: `POST /config`
Set pipeline config.
Request:
```json
{
  "window_seconds": 4.0,
  "hop_seconds": 0.5,
  "preproc": {"notch_hz": 60, "bandpass_hz": [1.0, 40.0], "reref": "car"},
  "viz": {"state_seconds": 10, "decimate": 4, "raw_plot_delay_samples": 18, "tail_trim_seconds": 2.0, "valid_wsum_threshold": 0.9},
  "model": {"mode": "mock|real"},
  "ttt": {"enabled": true, "calibration_seconds": 20, "steps_per_window": 1, "maintenance_interval_windows": 0, "lr": 0.0002, "grad_clip": 1.0}
}
```

Response:
```json
{"ok": true}
```

### Endpoint: `POST /control/start`
Starts worker thread.
Response:
```json
{"running": true}
```

### Endpoint: `POST /control/stop`
Stops worker thread.
Response:
```json
{"running": false}
```

### Endpoint: `POST /control/recalibrate`
Request:
```json
{"mode": "reset_and_calibrate|calibrate_only"}
```

Response:
```json
{"ok": true, "ttt_phase": "calibrating"}
```

### Endpoint: `GET /state`
Purpose: UI pulls latest state.

Query params:
- `channels` (comma-separated): default first 3; max 6 unless overridden within payload caps
- `seconds`: default 10, max 20
- `decimate`: default 4, min 1, max 10

**Payload cap rules (required):**
- Apply decimation before serialization
- Cap `max_points_per_channel` after decimation (e.g., 2000)
- If request would exceed caps, backend clamps `seconds` and/or increases decimation and returns the applied values in response.

Response:
```json
{
  "timestamp": 1739230000.12,
  "fs_hz": 250,
  "channels": ["C3","C4","Cz"],
  "applied": {"seconds": 10, "decimate": 4, "tail_trim_seconds": 2.0},
  "signals": {
    "raw_aligned": [[...],[...],[...]],
    "preproc": [[...],[...],[...]],
    "recon_base": [[...],[...],[...]],
    "recon_ttt": [[...],[...],[...]]
  },
  "metrics": {
    "windows_seen": 57,
    "ttt_phase": "calibrating|frozen",
    "loss_base_last": 0.82,
    "loss_ttt_last": 0.65,
    "ratio_last": 0.79,
    "ratio_ema": 0.83,
    "latency_ms_base_last": 18.4,
    "latency_ms_ttt_last": 24.9,
    "dropped_samples": 0
  },
  "viz": {"raw_plot_delay_samples": 18, "valid_wsum_threshold": 0.9}
}
```

---

## Streamlit UI

### Polling
- Poll `/state` at ~5 Hz (configurable)
- UI does not run inference or heavy compute

### Controls
- Channel multiselect
- seconds window (10-20)
- decimate (1-10)
- buttons:
  - Start / Stop
  - Recalibrate (reset & calibrate)

### Plots
1. Raw aligned (last N seconds)
2. Preprocessed (last N seconds)
3. Overlay per channel:
   - preproc vs base recon vs TTT recon (line plots)
   - NaNs break lines near recon tail (clean)
4. Loss over time:
   - loss_base and loss_ttt (rolling)
5. Ratio over time:
   - ratio and ratio_ema

### KPI tiles
- ratio_ema
- base latency / ttt latency
- ttt phase
- dropouts/jitter

---

## Manual Testing Modes

### Make targets (required)
- `make run-backend-synth-mock`
- `make run-backend-replay-mock`
- `make run-ui`
- `make test`

### Modes
1. **Streaming-only**: model disabled; render raw + preproc
2. **Model-only**: no stream; synth windows directly into model to validate recon/loss logic
3. **Full pipeline**: source + model + stitching + metrics
4. **Mock FM**: always available; used for all tests

---

## Testing

### Unit tests
- `ring_buffer` wraparound and slice correctness
- `recon_stitcher` WOLA correctness + tail masking behavior
- `preproc` basic sanity (notch reduces energy near notch frequency)
- `loss` computations stable (NMSE finite, eps handled)

### Integration tests
- worker + synth + mock model:
  - `/state` returns valid arrays
  - ratio_ema < 1.0 typically
- `/state` payload caps:
  - large requests are clamped; response includes applied params
- worker non-blocking:
  - even if worker sleeps 100ms, `/state` responds under threshold (e.g., 200ms)
- recalibration:
  - `/control/recalibrate` transitions phase back to calibrating

### UI smoke
- import Streamlit app module without error
- optional: minimal run in CI skipped if environment lacks display

---

## Acceptance Criteria
- `make test` passes
- `make run-backend-synth-mock` + `make run-ui` shows:
  - raw aligned stream scrolling smoothly
  - preproc stream
  - overlay recon tracks (base vs ttt) without boundary jumps
  - loss curves update
  - ratio_ema < 1 most of the time
- `make run-backend-replay-mock` works with bundled `sample_data.npz`
- `/state` remains responsive during adaptation steps

---

## Implementation Notes (guidance)
- Keep LSL optional via import guards; do not break tests if LSL missing.
- Decimate early, serialize late.
- Prefer NaN masking for invalid recon tail.
- Keep locks short; never hold lock during inference.
