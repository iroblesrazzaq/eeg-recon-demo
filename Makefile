PYTHON ?= python
UVICORN ?= uvicorn
STREAMLIT ?= streamlit

run-backend-synth-mock:
	EEG_AUTO_CONNECT_SOURCE=synth EEG_AUTO_START=1 EEG_MODEL_MODE=mock EEG_SYNTH_CHUNK_SAMPLES=10 $(UVICORN) eeg_recon_demo.api:app --host 0.0.0.0 --port 8000

run-backend-replay-mock:
	EEG_AUTO_CONNECT_SOURCE=replay EEG_AUTO_START=1 EEG_MODEL_MODE=mock EEG_REPLAY_PATH=data/sample_data.npz $(UVICORN) eeg_recon_demo.api:app --host 0.0.0.0 --port 8000

run-backend-bcic-mock:
	EEG_AUTO_CONNECT_SOURCE=replay EEG_AUTO_START=1 EEG_MODEL_MODE=mock EEG_REPLAY_PATH=data/bcic_a01t.npz EEG_REPLAY_CHUNK_SAMPLES=10 EEG_PREPROC_NOTCH_HZ=50 EEG_PREPROC_BANDPASS_LOW=0.1 EEG_PREPROC_BANDPASS_HIGH=75 EEG_PREPROC_REREF=none $(UVICORN) eeg_recon_demo.api:app --host 0.0.0.0 --port 8000

run-ui:
	$(STREAMLIT) run eeg_recon_demo/ui.py --server.port 8501

test:
	$(PYTHON) -m pytest
