"""Configuration management for Z_STT."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class HotkeyConfig:
    """Hotkey configuration."""
    keys: list[str] = field(default_factory=lambda: ["KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_SPACE"])


@dataclass
class AudioConfig:
    """Audio capture configuration."""
    sample_rate: int = 16000
    channels: int = 1
    device: Optional[str] = None  # None = default device


@dataclass
class STTConfig:
    """Speech-to-text configuration."""
    model_path: str = ""  # Path to .nemo file
    language: str = "en"
    punctuation: bool = True
    use_gpu: bool = False  # True = use GPU with CPU fallback, False = CPU only


@dataclass
class Config:
    """Main application configuration."""
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        return cls(
            hotkey=HotkeyConfig(**data.get("hotkey", {})),
            audio=AudioConfig(**data.get("audio", {})),
            stt=STTConfig(**data.get("stt", {})),
        )

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        """Load config from file or use defaults."""
        if config_path and config_path.exists():
            return cls.from_yaml(config_path)

        # Try default location
        default_path = Path(__file__).parent / "config.yaml"
        if default_path.exists():
            return cls.from_yaml(default_path)

        return cls()
