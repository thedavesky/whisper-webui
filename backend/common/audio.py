from io import BytesIO
import numpy as np
import faster_whisper
from pydantic import BaseModel
from fastapi import UploadFile
from typing import Annotated, Any, BinaryIO, Literal, Generator, Union, List, Tuple


class AudioInfo(BaseModel):
    duration: float


async def read_audio(file: UploadFile):
    """Read audio from "UploadFile". This resamples sampling rates to 16000."""
    file_content = await file.read()
    file_bytes = BytesIO(file_content)
    audio = faster_whisper.audio.decode_audio(file_bytes)
    duration = len(audio) / 16000
    return audio, AudioInfo(duration=duration)
