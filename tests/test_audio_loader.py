import numpy as np

from modules.diarize.audio_loader import load_audio


def test_load_audio_numpy_keeps_samples():
    out = load_audio(np.array([0.5, 1.2, -1.5], dtype=np.float64))
    assert out.dtype == np.float32
    assert np.allclose(out, [0.5, 1.2, -1.5])  # no int16 wrap-around
    assert np.allclose(load_audio(np.array([[0.2, 0.4], [1.0, -1.0]])), [0.3, 0.0])  # stereo -> mono
