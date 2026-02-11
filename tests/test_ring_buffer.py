import numpy as np

from eeg_recon_demo.ring_buffer import RingBuffer


def test_ring_buffer_wraparound_and_slice() -> None:
    rb = RingBuffer(n_channels=2, capacity=5)

    chunk1 = np.array([[1, 2, 3], [10, 20, 30]], dtype=np.float32)
    rb.append(chunk1)
    assert rb.latest_index == 3

    chunk2 = np.array([[4, 5, 6, 7], [40, 50, 60, 70]], dtype=np.float32)
    rb.append(chunk2)

    assert rb.latest_index == 7
    assert rb.earliest_index == 2

    out = rb.read_range(2, 7)
    expected = np.array([[3, 4, 5, 6, 7], [30, 40, 50, 60, 70]], dtype=np.float32)
    np.testing.assert_allclose(out, expected)

    last3 = rb.read_last(3)
    expected_last3 = np.array([[5, 6, 7], [50, 60, 70]], dtype=np.float32)
    np.testing.assert_allclose(last3, expected_last3)
