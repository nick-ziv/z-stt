"""Entry point for Z_STT: python -m z_stt"""

import argparse
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Z_STT - Live dictation with NVIDIA Canary",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m z_stt                      Run dictation app
  python -m z_stt --config my.yaml     Use custom config
  python -m z_stt --test-audio         Test microphone
  python -m z_stt --test-hotkey        Test hotkey detection
  python -m z_stt --test-inject "hi"   Test text injection
  python -m z_stt --test-stt audio.wav Test STT with audio file
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--test-audio",
        action="store_true",
        help="Test audio capture (record 3 seconds)",
    )
    parser.add_argument(
        "--test-hotkey",
        action="store_true",
        help="Test hotkey detection",
    )
    parser.add_argument(
        "--test-inject",
        type=str,
        metavar="TEXT",
        help="Test text injection",
    )
    parser.add_argument(
        "--test-stt",
        type=str,
        metavar="AUDIO_FILE",
        help="Test STT with an audio file",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to Canary .nemo model (overrides config)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Test modes
    if args.test_audio:
        from .audio import test_audio_capture
        audio = test_audio_capture(duration=3.0)

        # Optionally save to file
        try:
            import soundfile as sf
            out_path = Path("test_recording.wav")
            sf.write(out_path, audio, 16000)
            print(f"Saved to {out_path}")
        except ImportError:
            print("(install soundfile to save: pip install soundfile)")

        return 0

    if args.test_hotkey:
        from .config import Config
        config = Config.load(args.config)
        from .hotkey import test_hotkey
        test_hotkey(config.hotkey.keys)
        return 0

    if args.test_inject is not None:
        from .injector import test_inject
        success = test_inject(args.test_inject)
        return 0 if success else 1

    if args.test_stt:
        from .config import Config
        config = Config.load(args.config)
        model_path = args.model or config.stt.model_path

        if not model_path or model_path == "/path/to/canary-1b-flash.nemo":
            print("Error: Please specify model path with --model or in config.yaml")
            return 1

        from .stt import test_stt
        test_stt(args.test_stt, model_path)
        return 0

    # Run main app
    from .app import run_app
    from .config import Config

    # Load config and apply overrides
    config = Config.load(args.config)
    if args.model:
        config.stt.model_path = args.model

    run_app(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
