import numpy as np

from eeg_recon_demo.stitcher import ReconStitcher


def test_stitcher_tail_mask_applied() -> None:
    stitcher = ReconStitcher(n_channels=1, capacity=64, window_samples=8, valid_wsum_threshold=0.0)
    x = np.ones((1, 8), dtype=np.float32)

    stitcher.add_window(x, end_idx=8)
    stitcher.add_window(x, end_idx=12)

    recon = stitcher.extract_range(0, 12, tail_trim_samples=3)
    assert recon.shape == (1, 12)
    assert np.isnan(recon[0, -1])
    assert np.isnan(recon[0, -2])
    assert np.isnan(recon[0, -3])


def test_stitcher_wola_reasonable_values() -> None:
    stitcher = ReconStitcher(n_channels=1, capacity=128, window_samples=16, valid_wsum_threshold=0.0)
    x = np.full((1, 16), 2.0, dtype=np.float32)

    stitcher.add_window(x, end_idx=16)
    stitcher.add_window(x, end_idx=24)
    stitcher.add_window(x, end_idx=32)

    recon = stitcher.extract_range(8, 24, tail_trim_samples=0)
    finite = recon[np.isfinite(recon)]
    assert finite.size > 0
    assert np.allclose(np.median(finite), 2.0, atol=0.15)
