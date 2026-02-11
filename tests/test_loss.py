import numpy as np

from eeg_recon_demo.models import nmse


def test_nmse_finite_on_zero_variance_input() -> None:
    x = np.ones((2, 100), dtype=np.float32)
    x_hat = np.ones((2, 100), dtype=np.float32) * 1.1
    out = nmse(x, x_hat)
    assert np.isfinite(out)
    assert out >= 0
