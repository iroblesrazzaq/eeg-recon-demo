import numpy as np

from eeg_recon_demo.config import PreprocConfig
from eeg_recon_demo.preproc import StreamingPreprocessor


def test_notch_reduces_notch_frequency_energy() -> None:
    fs = 250
    t = np.arange(fs * 4, dtype=np.float32) / fs
    sig = np.sin(2 * np.pi * 60 * t) + 0.2 * np.sin(2 * np.pi * 10 * t)
    x = sig[None, :].astype(np.float32)

    pre = StreamingPreprocessor(fs_hz=fs, n_channels=1, config=PreprocConfig(notch_hz=60.0, bandpass_hz=None, reref="none"))
    _raw, y = pre.process(x)

    f = np.fft.rfftfreq(x.shape[1], d=1.0 / fs)
    x_fft = np.abs(np.fft.rfft(x[0]))
    y_fft = np.abs(np.fft.rfft(y[0]))

    notch_band = (f > 58) & (f < 62)
    before = float(np.mean(x_fft[notch_band]))
    after = float(np.mean(y_fft[notch_band]))

    assert after < before * 0.7
