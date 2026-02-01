# Z_STT - Live Dictation with NVIDIA Canary

System-wide speech-to-text dictation for Linux using NVIDIA's Canary-1B-Flash model. Hold a hotkey to record, release to transcribe and type into any application.

## Demo

<video src="https://github.com/nick-ziv/z-stt/raw/main/demo.mp4" controls width="100%"></video>

## Features

- **Push-to-talk dictation**: Hold hotkey to record, release to transcribe
- **System-wide**: Works in any application (text editors, browsers, terminals)
- **Local inference**: Runs entirely on your machine using NVIDIA NeMo
- **Fast**: Canary-1B-Flash achieves 1000+ real-time factor on GPU
- **CPU support**: Works without GPU (slower but functional)

## Requirements

- Linux
- Python 3.10+
- Optional NVIDIA GPU with 4GB+ VRAM (for faster inference)

## Quick Start

```bash
# Clone the repository
git clone https://github.com/nick-ziv/z-stt.git
cd z-stt

# Run the install script
./install.sh

# Download the Canary model (see below)

# Test your setup
source venv/bin/activate
python -m z_stt --test-audio

# Run the app
python -m z_stt
```

## Download the Model

Z_STT uses NVIDIA's Canary-1B-Flash model (~1.1GB). Download it from HuggingFace:

### Option 1: Using huggingface-cli

```bash
pip install huggingface_hub
huggingface-cli download nvidia/canary-1b-flash canary-1b-flash.nemo --local-dir ./
```

### Option 2: Using Python

```python
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="nvidia/canary-1b-flash",
    filename="canary-1b-flash.nemo",
    local_dir="./"
)
```

### Option 3: Manual download

1. Visit [nvidia/canary-1b-flash](https://huggingface.co/nvidia/canary-1b-flash)
2. Download `canary-1b-flash.nemo`
3. Place it in the project directory

After downloading, verify the path in `z_stt/config.yaml`:

```yaml
stt:
  model_path: "./canary-1b-flash.nemo"
```

## Installation (Manual)

```bash
# System dependencies
sudo apt install wtype libportaudio2

# Add yourself to input group (required for hotkey detection)
sudo usermod -a -G input $USER
# Log out and back in for group change to take effect

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

## Configuration

Edit `z_stt/config.yaml`:

```yaml
hotkey:
  keys: ["KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_SPACE"]

stt:
  model_path: "./canary-1b-flash.nemo"
  language: "en"
  punctuation: true
  use_gpu: false  # Set to true for GPU acceleration
```

## Usage

```bash
# Run the dictation app
python -m z_stt

# Or use the wrapper script
./start.sh

# Test individual components
python -m z_stt --test-audio      # Test microphone
python -m z_stt --test-hotkey     # Test hotkey detection
python -m z_stt --test-inject "hello"  # Test text injection
```

**How to use:**
1. Run `python -m z_stt`
2. Wait for "Z_STT ready!" message
3. Hold your hotkey combo (default: Ctrl+Shift+Space)
4. Speak your text
5. Release the hotkey
6. Text appears in the active window

## GPU vs CPU Mode

By default, Z_STT runs on CPU. To enable GPU acceleration:

1. Ensure you have an NVIDIA GPU with 4GB+ VRAM
2. Install CUDA-enabled PyTorch
3. Set `use_gpu: true` in `z_stt/config.yaml`

GPU mode provides significantly faster transcription (~10x speedup).

## How It Works

1. **Hotkey Listener** (evdev): Monitors keyboard for configured hotkey combo
2. **Audio Capture** (sounddevice): Records from microphone at 16kHz
3. **STT Engine** (NeMo): Transcribes audio using Canary model in separate process
4. **Text Injector** (wtype): Types transcribed text into active window

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Main Process                                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │ Hotkey      │  │ Audio       │  │ Text        │          │
│  │ Listener    │──│ Capture     │  │ Injector    │          │
│  │ (Thread)    │  │ (Thread)    │  │             │          │
│  └─────────────┘  └──────┬──────┘  └──────▲──────┘          │
│                          │                │                 │
└──────────────────────────┼────────────────┼─────────────────┘
                           ▼                │
┌─────────────────────────────────────────────────────────────┐
│  STT Process                                                │
│  - Loads Canary model once                                  │
│  - Receives audio chunks via queue                          │
│  - Returns transcribed text                                 │
└─────────────────────────────────────────────────────────────┘
```

## Troubleshooting

See [INSTALL.md](INSTALL.md) for detailed troubleshooting steps.

Common issues:
- **"No keyboard device found"**: Add yourself to the `input` group and re-login
- **"No text injection tool found"**: Install wtype: `sudo apt install wtype`
- **Model loading fails**: Check the model path and ensure you have enough RAM/VRAM

## License

MIT
