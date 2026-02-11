# AGENTS.md

# Agent Instructions (Codex / Implementation Assistant)

## Role
You are the implementation agent for this repo. You must translate `spec.md` into a working codebase with:
- FastAPI backend
- Streamlit UI
- mockable stream sources
- mock and real model modes
- robust testing
- smooth real-time visuals (no stutter / no tail-jumps)

## Non-negotiable requirements
1. Backend compute loop MUST run in a dedicated `threading.Thread`.
2. Reconstruction MUST use weighted overlap-add (Hann).
3. Recon tail MUST be trimmed and/or masked (NaN) to prevent right-edge instability.
4. Raw plotting MUST be visually aligned to preproc via a configurable `raw_plot_delay_samples`.
5. `/state` must enforce payload size caps (seconds max, decimate before JSON, channel caps).
6. Must support `synth` + `mock model` end-to-end, and tests must pass without LSL or GPU.

## Implementation priorities
1. Correctness + smooth demo behavior > micro-optimizations.
2. Keep dependencies light: numpy, scipy, fastapi, uvicorn, streamlit, pytest.  
   PyTorch only required for `real` model mode; mock mode must work without it.
3. Prefer clear code and comments over cleverness.

## Key design constraints
- Avoid holding locks during inference or large array ops.
- State reads should copy minimal slices outside locks.
- Return NaNs for invalid recon tail to break lines in Streamlit plots.
- All arrays should be `float32` to reduce memory and JSON size.

## Deliverables checklist
- `spec.md` implemented faithfully
- `README.md` with quickstart and demo commands
- `Makefile` with targets:
  - run-backend-synth-mock
  - run-backend-replay-mock
  - run-ui
  - test
- Bundled `data/sample_data.npz` (small)
- Tests:
  - ring buffer
  - stitcher tail mask
  - preproc sanity
  - worker non-blocking + API contracts
  - recalibrate endpoint

## Coding standards
- Python 3.11+
- Type hints for public functions
- Pydantic models for API requests/responses
- Modular structure per spec
- Deterministic mock behavior with seeded RNG

## Step-by-step build plan
1. Implement core utilities:
   - config models
   - ring buffer (append + slice by seconds)
   - recon stitcher (Hann WOLA + wsum + tail masking helpers)
2. Implement stream sources:
   - synth source
   - replay source (.npz)
   - LSL client behind optional import guard
3. Implement preprocessing:
   - scipy.signal notch + bandpass (Butterworth)
   - CAR reref
   - expose `raw_plot_delay_samples` (config)
4. Implement model interfaces:
   - mock model (base + ttt)
   - real model placeholder (PyTorch hook + device select)
5. Implement backend worker:
   - thread loop that reads from source, updates buffers, runs inference, stitches recon, updates metrics
   - never block FastAPI handlers
6. Implement FastAPI endpoints:
   - connect/config/start/stop/recalibrate/state/health
7. Implement Streamlit app:
   - polling /state
   - plots: raw_aligned, preproc, overlay recons
   - loss & ratio plots
   - controls: start/stop/recalibrate
8. Tests + fix edge cases:
   - validate tail masking and payload caps
   - ensure /state responsiveness even if worker sleeps
9. Polish:
   - docs and make targets
   - sensible defaults and error messages

## Known pitfalls to avoid
- Returning the newest recon tail without trimming/masking (will “jump”).
- JSON serialization of too much data (must decimate + cap).
- Overlaying raw vs preproc without alignment delay (looks like phase error).
- Running inference inside request handler (causes stutter/timeouts).
- Requiring LSL or PyTorch for tests (mock mode must be self-contained).

## What “done” looks like
Running these commands should work on a typical laptop:

- `make run-backend-synth-mock`
- `make run-ui`
- Observe smooth streaming plots + stable recon overlays + ratio_ema < 1.

And:
- `make test` passes.

