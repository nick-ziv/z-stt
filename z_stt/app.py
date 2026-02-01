"""Main application orchestrator for Z_STT."""

import logging
from enum import Enum, auto
from pathlib import Path
from threading import Lock
from typing import Optional

from .audio import AudioCapture
from .config import Config
from .hotkey import HotkeyListener
from .injector import TextInjector
from .stt import CanaryEngine

logger = logging.getLogger(__name__)


class AppState(Enum):
    """Application state machine states."""

    IDLE = auto()
    RECORDING = auto()
    PROCESSING = auto()


class DictationApp:
    """Main dictation application.

    Orchestrates hotkey detection, audio capture, STT, and text injection.
    """

    def __init__(self, config: Config):
        """Initialize the dictation app.

        Args:
            config: Application configuration.
        """
        self.config = config
        self._state = AppState.IDLE
        self._state_lock = Lock()

        # Components (initialized on start)
        self._audio: Optional[AudioCapture] = None
        self._stt: Optional[CanaryEngine] = None
        self._hotkey: Optional[HotkeyListener] = None
        self._injector: Optional[TextInjector] = None

    def start(self) -> None:
        """Start the dictation app."""
        logger.info("Starting Z_STT...")

        # Initialize components
        self._audio = AudioCapture(device=self.config.audio.device)

        self._stt = CanaryEngine(
            model_path=self.config.stt.model_path,
            language=self.config.stt.language,
            punctuation=self.config.stt.punctuation,
            use_gpu=self.config.stt.use_gpu,
        )

        self._injector = TextInjector()

        self._hotkey = HotkeyListener(
            keys=self.config.hotkey.keys,
            on_press=self._on_hotkey_press,
            on_release=self._on_hotkey_release,
        )

        # Start STT engine (this loads the model)
        print("Loading STT model (this may take a moment)...")
        self._stt.start()

        # Start hotkey listener
        self._hotkey.start()

        print(f"\nZ_STT ready!")
        print(f"Hold {' + '.join(self.config.hotkey.keys)} to dictate")
        print("Press Ctrl+C to exit\n")

    def stop(self) -> None:
        """Stop the dictation app."""
        logger.info("Stopping Z_STT...")

        if self._hotkey:
            self._hotkey.stop()

        if self._stt:
            self._stt.stop()

        logger.info("Z_STT stopped")

    def _on_hotkey_press(self) -> None:
        """Handle hotkey press - start recording."""
        with self._state_lock:
            if self._state != AppState.IDLE:
                return
            self._state = AppState.RECORDING

        logger.info("Recording started")
        print("Recording... (release hotkey to finish)")

        self._audio.start_recording()

    def _on_hotkey_release(self) -> None:
        """Handle hotkey release - stop recording and transcribe."""
        with self._state_lock:
            if self._state != AppState.RECORDING:
                return
            self._state = AppState.PROCESSING

        # Stop recording and get audio
        audio = self._audio.stop_recording()

        if len(audio) < 1600:  # Less than 0.1 seconds
            logger.warning("Recording too short, ignoring")
            print("(recording too short)")
            with self._state_lock:
                self._state = AppState.IDLE
            return

        # Transcribe
        print("Transcribing...")
        logger.info(f"Transcribing {len(audio)/16000:.2f}s of audio")

        try:
            text = self._stt.transcribe(audio)
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            print(f"Error: {e}")
            with self._state_lock:
                self._state = AppState.IDLE
            return

        if not text or not text.strip():
            logger.info("No speech detected")
            print("(no speech detected)")
            with self._state_lock:
                self._state = AppState.IDLE
            return

        # Inject text
        logger.info(f"Injecting: {text}")
        print(f">>> {text}")

        try:
            self._injector.inject(text)
        except Exception as e:
            logger.error(f"Text injection failed: {e}")
            print(f"Injection error: {e}")

        with self._state_lock:
            self._state = AppState.IDLE

    def run(self) -> None:
        """Run the app until interrupted."""
        self.start()

        try:
            # Keep running until interrupted
            import time
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.stop()


def run_app(config_path: Optional[Path] = None) -> None:
    """Run the dictation app.

    Args:
        config_path: Optional path to config file.
    """
    config = Config.load(config_path)

    if not config.stt.model_path or config.stt.model_path == "/path/to/canary-1b-flash.nemo":
        print("Error: Please set the model path in config.yaml")
        print(f"Edit: {Path(__file__).parent / 'config.yaml'}")
        return

    app = DictationApp(config)
    app.run()
