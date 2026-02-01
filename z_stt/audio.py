"""Audio capture using sounddevice."""

import logging
from threading import Event
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class AudioCapture:
    """Captures audio from microphone using sounddevice.

    Records at 16kHz mono (required by Canary model).
    Uses callback-based capture for low latency.
    """

    SAMPLE_RATE = 16000
    CHANNELS = 1
    DTYPE = "float32"
    CHUNK_SIZE = 1024  # ~64ms at 16kHz

    def __init__(self, device: Optional[str] = None):
        """Initialize audio capture.

        Args:
            device: Audio device name or index. None for default.
        """
        self.device = device
        self._stream: Optional[sd.InputStream] = None
        self._is_recording = Event()
        self._audio_chunks: list[np.ndarray] = []

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        """Callback invoked by sounddevice for each audio chunk."""
        if status:
            logger.warning(f"Audio status: {status}")
        if self._is_recording.is_set():
            self._audio_chunks.append(indata.copy())

    def start_recording(self) -> None:
        """Begin capturing audio."""
        self._audio_chunks = []
        self._is_recording.set()

        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=self.CHANNELS,
            dtype=self.DTYPE,
            blocksize=self.CHUNK_SIZE,
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info("Recording started")

    def stop_recording(self) -> np.ndarray:
        """Stop recording and return accumulated audio.

        Returns:
            Audio data as float32 numpy array, shape (samples,)
        """
        self._is_recording.clear()

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        if not self._audio_chunks:
            logger.warning("No audio recorded")
            return np.array([], dtype=np.float32)

        # Concatenate all chunks and flatten to 1D
        audio = np.concatenate(self._audio_chunks, axis=0)
        audio = audio.flatten()

        duration = len(audio) / self.SAMPLE_RATE
        logger.info(f"Recording stopped: {duration:.2f}s, {len(audio)} samples")

        return audio

    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._is_recording.is_set()


def test_audio_capture(duration: float = 3.0) -> np.ndarray:
    """Test audio capture by recording for a few seconds.

    Args:
        duration: Recording duration in seconds.

    Returns:
        Recorded audio data.
    """
    import time

    print(f"Recording for {duration} seconds...")
    capture = AudioCapture()
    capture.start_recording()
    time.sleep(duration)
    audio = capture.stop_recording()
    print(f"Recorded {len(audio)} samples ({len(audio)/16000:.2f}s)")

    # Check if we got actual audio (not silence)
    rms = np.sqrt(np.mean(audio**2))
    print(f"RMS level: {rms:.6f}")
    if rms < 0.001:
        print("Warning: Audio level very low - check microphone")

    return audio
