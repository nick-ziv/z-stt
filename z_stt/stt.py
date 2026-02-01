"""Speech-to-text engine using NVIDIA Canary model."""

import logging
import multiprocessing as mp
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def _stt_worker(
    model_path: str,
    language: str,
    punctuation: bool,
    use_gpu: bool,
    audio_queue: mp.Queue,
    result_queue: mp.Queue,
    control_queue: mp.Queue,
) -> None:
    """Worker process that loads model and handles transcription requests.

    Runs in a separate process to avoid GIL issues and isolate GPU memory.
    """
    import torch
    from nemo.collections.asr.models import EncDecMultiTaskModel

    logger.info(f"Loading Canary model from {model_path}...")

    # Load model
    if model_path.endswith(".nemo"):
        model = EncDecMultiTaskModel.restore_from(model_path)
    else:
        model = EncDecMultiTaskModel.from_pretrained(model_path)

    # Select device: GPU with CPU fallback if use_gpu=True, otherwise CPU only
    if use_gpu:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    logger.info(f"Using device: {device}")
    model = model.to(device)
    model.eval()

    # Configure for low-latency inference
    decode_cfg = model.cfg.decoding
    decode_cfg.beam.beam_size = 1  # Greedy decoding for speed
    model.change_decoding_strategy(decode_cfg)

    logger.info("Model ready")

    # Signal ready
    result_queue.put(("ready", None))

    while True:
        try:
            cmd = control_queue.get(timeout=0.1)
            if cmd == "shutdown":
                logger.info("STT worker shutting down")
                break
        except:
            pass

        try:
            audio = audio_queue.get(timeout=0.1)
            if audio is None:
                continue

            logger.debug(f"Transcribing {len(audio)} samples...")
            text = ""

            with torch.no_grad():
                # Ensure audio is float32 normalized to [-1, 1]
                if audio.dtype == np.int16:
                    audio_np = audio.astype(np.float32) / 32768.0
                elif audio.dtype == np.float32:
                    audio_np = audio
                else:
                    audio_np = audio.astype(np.float32)

                # Ensure 1D
                audio_np = audio_np.flatten()

                # Pass numpy array directly (not file path) with source/target lang
                results = model.transcribe(
                    audio_np,
                    batch_size=1,
                    source_lang=language,
                    target_lang=language,
                    pnc="yes" if punctuation else "no",
                )

                if results and len(results) > 0:
                    text = results[0].text if hasattr(results[0], "text") else str(results[0])
                else:
                    text = ""

            logger.debug(f"Transcription: {text}")
            result_queue.put(("result", text))

        except Exception as e:
            if "Empty" not in str(type(e)):
                logger.error(f"STT error: {e}")
                result_queue.put(("error", str(e)))


class CanaryEngine:
    """NVIDIA Canary speech-to-text engine.

    Runs inference in a separate process to avoid blocking the main thread
    and to isolate GPU memory management.
    """

    def __init__(
        self,
        model_path: str,
        language: str = "en",
        punctuation: bool = True,
        use_gpu: bool = False,
    ):
        """Initialize the Canary engine.

        Args:
            model_path: Path to .nemo file or HuggingFace model name.
            language: Source language code (e.g., "en", "de", "es", "fr").
            punctuation: Enable punctuation and capitalization.
            use_gpu: If True, use GPU with CPU fallback. If False, use CPU only.
        """
        self.model_path = model_path
        self.language = language
        self.punctuation = punctuation
        self.use_gpu = use_gpu

        self._process: Optional[mp.Process] = None
        self._audio_queue: mp.Queue = mp.Queue()
        self._result_queue: mp.Queue = mp.Queue()
        self._control_queue: mp.Queue = mp.Queue()
        self._ready = False

    def start(self) -> None:
        """Start the STT worker process."""
        if self._process is not None:
            return

        logger.info("Starting STT engine...")
        self._process = mp.Process(
            target=_stt_worker,
            args=(
                self.model_path,
                self.language,
                self.punctuation,
                self.use_gpu,
                self._audio_queue,
                self._result_queue,
                self._control_queue,
            ),
            daemon=True,
        )
        self._process.start()

        # Wait for ready signal
        logger.info("Waiting for model to load...")
        while True:
            try:
                msg_type, _ = self._result_queue.get(timeout=120)
                if msg_type == "ready":
                    self._ready = True
                    logger.info("STT engine ready")
                    break
            except:
                if not self._process.is_alive():
                    raise RuntimeError("STT worker process died during startup")

    def stop(self) -> None:
        """Stop the STT worker process."""
        if self._process is None:
            return

        self._control_queue.put("shutdown")
        self._process.join(timeout=5)

        if self._process.is_alive():
            logger.warning("Force terminating STT process")
            self._process.terminate()

        self._process = None
        self._ready = False

    def transcribe(self, audio: np.ndarray, timeout: float = 30.0) -> str:
        """Transcribe audio to text.

        Args:
            audio: Audio data as float32 numpy array at 16kHz.
            timeout: Maximum time to wait for result.

        Returns:
            Transcribed text.
        """
        if not self._ready:
            raise RuntimeError("STT engine not started")

        if len(audio) == 0:
            return ""

        # Send audio to worker
        self._audio_queue.put(audio)

        # Wait for result
        try:
            msg_type, result = self._result_queue.get(timeout=timeout)
            if msg_type == "error":
                raise RuntimeError(f"Transcription failed: {result}")
            return result or ""
        except Exception as e:
            logger.error(f"Transcription timeout or error: {e}")
            return ""

    def is_ready(self) -> bool:
        """Check if engine is ready for transcription."""
        return self._ready

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


def test_stt(audio_path: str, model_path: str) -> str:
    """Test STT with an audio file.

    Args:
        audio_path: Path to WAV file (16kHz mono).
        model_path: Path to Canary .nemo file.

    Returns:
        Transcribed text.
    """
    print(f"Loading audio from {audio_path}...")
    audio, sr = sf.read(audio_path, dtype="float32")

    if sr != 16000:
        print(f"Warning: Audio is {sr}Hz, resampling to 16kHz...")
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)  # Convert to mono

    print(f"Audio: {len(audio)} samples ({len(audio)/16000:.2f}s)")

    print(f"Loading model from {model_path}...")
    engine = CanaryEngine(model_path)
    engine.start()

    print("Transcribing...")
    text = engine.transcribe(audio)
    print(f"Result: {text}")

    engine.stop()
    return text
