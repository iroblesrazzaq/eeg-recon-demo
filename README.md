# EEG FM Live Recon Demo

FastAPI backend + Streamlit UI for real-time EEG reconstruction visualization with:
- stream sources (`synth`, `replay`, optional `lsl`)
- base vs TTT recon comparison
- Hann weighted overlap-add stitching
- recon tail masking for stable overlays
- responsive `/state` endpoint with payload caps

## Requirements
- Python 3.11+

## Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Quickstart
Start backend in synth + mock mode:
```bash
make run-backend-synth-mock
```

Start UI:
```bash
make run-ui
```

Replay mode:
```bash
make run-backend-replay-mock
```

Run tests:
```bash
make test
```

## Smoothness Tips
- In UI, keep `Decimate=1` and `Poll Hz` around `10-20`.
- Click `Apply Smooth Config` and set `Hop seconds` to `0.1` for smoother recon updates.
- Use synth chunk size `10` samples (already set by `make run-backend-synth-mock`).

## API Endpoints
- `GET /health`
- `POST /stream/connect`
- `POST /config`
- `POST /control/start`
- `POST /control/stop`
- `POST /control/recalibrate`
- `GET /state`

## Notes
- LSL is optional and import-guarded (`pylsl` not required for tests).
- Mock mode is deterministic and designed to keep `ratio_ema < 1` most of the time.
- `/state` clamps channels/seconds/decimation to enforce payload caps.
