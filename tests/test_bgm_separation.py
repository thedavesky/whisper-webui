import gradio as gr
import pytest
import torch
import os

from modules.utils.paths import *
from modules.whisper.whisper_factory import WhisperFactory
from modules.whisper.data_classes import *
from test_config import *
from test_transcription import download_file, run_asr_pipeline


@pytest.mark.skipif(
    not is_cuda_available(),
    reason="Skipping because the test only works on GPU"
)
@pytest.mark.parametrize(
    "whisper_type,vad_filter,bgm_separation,diarization",
    [
        (WhisperImpl.WHISPER.value, False, True, False),
        (WhisperImpl.FASTER_WHISPER.value, False, True, False),
        (WhisperImpl.INSANELY_FAST_WHISPER.value, False, True, False)
    ]
)
def test_bgm_separation_pipeline(
    whisper_type: str,
    vad_filter: bool,
    bgm_separation: bool,
    diarization: bool,
):
    run_asr_pipeline(whisper_type, vad_filter, bgm_separation, diarization)


@pytest.mark.skipif(
    not is_cuda_available(),
    reason="Skipping because the test only works on GPU"
)
@pytest.mark.parametrize(
    "whisper_type,vad_filter,bgm_separation,diarization",
    [
        (WhisperImpl.WHISPER.value, True, True, False),
        (WhisperImpl.FASTER_WHISPER.value, True, True, False),
        (WhisperImpl.INSANELY_FAST_WHISPER.value, True, True, False)
    ]
)
def test_bgm_separation_with_vad_pipeline(
    whisper_type: str,
    vad_filter: bool,
    bgm_separation: bool,
    diarization: bool,
):
    run_asr_pipeline(whisper_type, vad_filter, bgm_separation, diarization)



def test_voc_ft_separation():
    from modules.uvr.music_separator import MusicSeparator

    separator = MusicSeparator()
    instrumental, vocals, _, sample_rate = separator.separate(
        audio=TEST_FILE_PATH,
        model_name="UVR-MDX-NET-Voc_FT",
        device="cuda" if is_cuda_available() else "cpu",
    )
    separator.offload()

    assert sample_rate > 0
    assert vocals.shape == instrumental.shape
    assert vocals.ndim == 2 and vocals.shape[1] == 2
    assert abs(vocals).max() > 0
