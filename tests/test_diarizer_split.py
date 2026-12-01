import numpy as np
import pandas as pd

from modules.diarize.diarizer import Diarizer
from modules.whisper.data_classes import Segment, Word


def run_with_fake_pipe(segments):
    diarizer = Diarizer()
    diarizer.pipe = lambda audio: pd.DataFrame({
        "speaker": ["SPEAKER_00", "SPEAKER_01"],
        "start": [0.0, 2.0],
        "end": [2.0, 4.0],
    })
    result, _ = diarizer.run(np.zeros(16000, dtype=np.float32), segments, use_auth_token=None,
                             device=diarizer.device)
    return [(s.start, s.end, s.text) for s in result]


def test_segment_split_on_word_speaker_change():
    words = [Word(start=0.0, end=0.8, word=" Is"), Word(start=0.8, end=1.5, word=" it?"),
             Word(start=2.2, end=3.0, word=" Yes."), Word(start=3.0, end=3.5, word=" Sure.")]
    result = run_with_fake_pipe([Segment(start=0.0, end=3.5, text=" Is it? Yes. Sure.", words=words)])
    assert result == [(0.0, 1.5, "SPEAKER_00|Is it?"), (2.2, 3.5, "SPEAKER_01|Yes. Sure.")]


def test_segment_without_words_keeps_one_label():
    result = run_with_fake_pipe([Segment(start=0.0, end=3.5, text=" Is it? Yes.")])
    assert result == [(0.0, 3.5, "SPEAKER_00|Is it? Yes.")]  # 2.0 s overlap with SPEAKER_00 vs 1.5 s
