import numpy as np

from app.zipformer import pcm_to_f32


def test_pcm_bytes_become_float_samples():
    samples = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    decoded = pcm_to_f32(samples.tobytes() + b"\x00")
    assert decoded.dtype == np.float32
    assert decoded.tolist() == [0.0, 0.5, -0.25]


def test_short_pcm_is_empty():
    assert pcm_to_f32(b"\x00\x01").size == 0
