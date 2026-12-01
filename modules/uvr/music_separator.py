from typing import Optional, Union, List, Dict
import numpy as np
import librosa
import soundfile as sf
import os
import threading
import gradio as gr
from datetime import datetime
import traceback

from modules.utils.paths import UVR_MODELS_DIR, UVR_OUTPUT_DIR
from modules.utils.files_manager import is_video
from modules.utils.device_manager import get_device, free_device_memory
from modules.diarize.audio_loader import load_audio
from modules.utils.logger import get_logger
logger = get_logger()

try:
    from uvr.models import MDX, Demucs, VrNetwork, MDXC
    import uvr.models as _uvr_models

    _uvr_download_model = _uvr_models.download_model

    def _download_model_if_missing(model_name, model_arch, model_path=None, save_path=None, logger=None):
        # uvr only looks for cached weights in its package dir, so it re-downloads into model_dir on every load
        if save_path and model_path and all(
                os.path.isfile(os.path.join(save_path, url.split("/")[-1])) for url in model_path):
            return save_path
        return _uvr_download_model(model_name=model_name, model_arch=model_arch, model_path=model_path,
                                   save_path=save_path, logger=logger)

    _uvr_models.download_model = _download_model_if_missing

    # uvr's models.json lacks Voc_FT; its params are already in model_data.json (hash 77d07b26...)
    _uvr_models.models_json["mdx"].setdefault("UVR-MDX-NET-Voc_FT", {"model_path": [
        "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"]})
except Exception as e:
    logger.warning(
        "Failed to import uvr. BGM separation feature will not work. "
        "Please open an issue on GitHub if you encounter this error. "
        f"Error: {type(e).__name__}: {traceback.format_exc()}"
    )


class MusicSeparator:
    def __init__(self,
                 model_dir: Optional[str] = UVR_MODELS_DIR,
                 output_dir: Optional[str] = UVR_OUTPUT_DIR):
        self.model = None
        # One job at a time: jobs share (and offload) the same model
        self._lock = threading.Lock()
        self.device = get_device()
        self.available_devices = ["cpu", "cuda", "xpu", "mps"]
        self.model_dir = model_dir
        self.output_dir = output_dir
        instrumental_output_dir = os.path.join(self.output_dir, "instrumental")
        vocals_output_dir = os.path.join(self.output_dir, "vocals")
        os.makedirs(instrumental_output_dir, exist_ok=True)
        os.makedirs(vocals_output_dir, exist_ok=True)
        self.available_models = ["UVR-MDX-NET-Voc_FT", "UVR-MDX-NET-Inst_HQ_4", "UVR-MDX-NET-Inst_3"]
        self.default_model = self.available_models[0]
        self.current_model_size = self.default_model
        self.model_config = {"segment_size": 256}

    def update_model(self,
                     model_name: str = "UVR-MDX-NET-Inst_1",
                     device: Optional[str] = None,
                     segment_size: int = 256):
        """
        Update model with the given model name

        Args:
            model_name (str): Model name.
            device (str): Device to use for the model.
            segment_size (int): Segment size for the prediction.
        """
        if device is None:
            device = self.device

        self.device = device
        self.model_config = {"segment_size": segment_size}
        self.current_model_size = model_name
        # Copy: uvr adds keys to other_metadata, which would break the reload check in separate()
        self.model = MDX(name=model_name,
                         other_metadata=dict(self.model_config),
                         device=self.device,
                         logger=None,
                         model_dir=self.model_dir)

    def separate(self,
                 audio: Union[str, np.ndarray],
                 model_name: str,
                 device: Optional[str] = None,
                 segment_size: int = 256,
                 save_file: bool = False,
                 progress: gr.Progress = gr.Progress(),
                 output_name: Optional[str] = None) -> tuple[np.ndarray, np.ndarray, List, int]:
        """
        Separate the background music from the audio.

        Args:
            audio (Union[str, np.ndarray]): Audio path or numpy array.
            model_name (str): Model name.
            device (str): Device to use for the model.
            segment_size (int): Segment size for the prediction.
            save_file (bool): Whether to save the separated audio to output path or not.
            progress (gr.Progress): Gradio progress indicator.
            output_name (Optional[str]): Base name of the saved files. Defaults to the input name or a timestamp.

        Returns:
            A Tuple of
            np.ndarray: Instrumental numpy arrays.
            np.ndarray: Vocals numpy arrays.
            The model predicts its primary stem and the other one is the residual (mix - primary):
            Voc_FT predicts vocals, the Inst models predict instrumental.
            file_paths: List of file paths where the separated audio is saved. Return empty when save_file is False.
            int: Sample rate of the separated audio.
        """
        with self._lock:
            if isinstance(audio, str):
                output_filename, ext = os.path.basename(audio), ".wav"
                output_filename, orig_ext = os.path.splitext(output_filename)

                try:
                    sample_rate = None if is_video(audio) else sf.info(audio).samplerate
                except sf.LibsndfileError:
                    sample_rate = None
                if sample_rate is None:
                    # Decode via ffmpeg so UVR never falls back to librosa's deprecated audioread;
                    # 44.1 kHz because UVR/MDX models degrade badly on 16 kHz input
                    audio = load_audio(audio, sr=44100)
                    sample_rate = 44100
            else:
                timestamp = datetime.now().strftime("%m%d%H%M%S")
                output_filename, ext = f"UVR-{timestamp}", ".wav"
                # Numpy callers (REST API) pass 16 kHz; UVR/MDX models degrade badly unless given ~44.1 kHz
                audio = librosa.resample(audio, orig_sr=16000, target_sr=44100)
                sample_rate = 44100
            if output_name is not None:
                output_filename = output_name

            model_config = {"segment_size": segment_size}

            if (self.model is None or
                    self.current_model_size != model_name or
                    self.model_config != model_config or
                    self.model.sample_rate != sample_rate or
                    self.device != device):
                progress(0, desc="Initializing UVR Model..")
                self.update_model(
                    model_name=model_name,
                    device=device,
                    segment_size=segment_size
                )
                self.model.sample_rate = sample_rate

            desc = "Separating background music from the audio.."
            progress(0, desc=desc)
            # uvr has no progress hook, but MDX demix calls model_run exactly once per chunk
            # (mdx_batch_size=1, denoise=False), so counting the calls tracks the chunk loop.
            n_samples = sf.info(audio).frames if isinstance(audio, str) else audio.shape[-1]
            total_chunks = self._count_chunks(n_samples)
            model_run, done = self.model.model_run, [0]

            def counted_model_run(spek):
                done[0] += 1
                progress(min(done[0] / total_chunks, 1.0), desc=desc)
                return model_run(spek)

            self.model.model_run = counted_model_run
            try:
                result = self.model(audio)
            finally:
                self.model.model_run = model_run
            instrumental, vocals = result["instrumental"].T, result["vocals"].T

            file_paths = []
            if save_file:
                instrumental_output_path = os.path.join(self.output_dir, "instrumental", f"{output_filename}-instrumental{ext}")
                vocals_output_path = os.path.join(self.output_dir, "vocals", f"{output_filename}-vocals{ext}")
                sf.write(instrumental_output_path, instrumental, sample_rate, format="WAV")
                sf.write(vocals_output_path, vocals, sample_rate, format="WAV")
                file_paths += [instrumental_output_path, vocals_output_path]

            return instrumental, vocals, file_paths, sample_rate

    def _count_chunks(self, n_samples: int) -> int:
        """Number of chunks uvr's mdx_interface.demix() runs the model on (mirrors its padding and step math)."""
        params = self.model.other_metadata
        trim = params["n_fft"] // 2
        chunk_size = params["hop"] * (params["segment_size"] - 1)
        gen_size = chunk_size - 2 * trim
        length = trim + n_samples + (gen_size + trim - n_samples % gen_size)
        step = chunk_size - params["n_fft"]  # overlap_mdx is None in uvr's defaults
        return max(1, -(-length // step))

    def separate_files(self,
                       files: List,
                       model_name: str,
                       device: Optional[str] = None,
                       segment_size: int = 256,
                       save_file: bool = True,
                       progress: gr.Progress = gr.Progress()) -> List[str]:
        """Separate the background music from the audio files. Returns only last Instrumental and vocals file paths
        to display into gr.Audio()"""
        for file_path in files:
            instrumental, vocals, file_paths, _ = self.separate(
                audio=file_path,
                model_name=model_name,
                device=device,
                segment_size=segment_size,
                save_file=save_file,
                progress=progress
            )
        return file_paths

    def offload(self):
        """Offload the model and free up the memory"""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
            free_device_memory(self.device)
