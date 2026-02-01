# Installation Guide

## Prerequisites

- Linux (Wayland or X11)
- Python 3.10+
- NVIDIA GPU with 4GB+ VRAM (optional, for faster inference)

## Step 1: Install System Dependencies

```bash
# For Wayland
sudo apt install wtype libportaudio2

# For X11
sudo apt install xdotool libportaudio2
```

- **wtype**: Types text into Wayland windows
- **xdotool**: Types text into X11 windows
- **libportaudio2**: Audio library for microphone capture

## Step 2: Add Yourself to the Input Group

This is required for global hotkey detection via evdev:

```bash
sudo usermod -a -G input $USER
```

**Important:** Log out and back in for the group change to take effect.

Verify with:
```bash
groups | grep input
```

## Step 3: Install Python Dependencies

### Quick install (recommended)

```bash
./install.sh
```

### Manual install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

This installs:
- `nemo_toolkit[asr]` - NVIDIA NeMo for Canary model
- `torch` - PyTorch backend
- `sounddevice` - Audio capture
- `evdev` - Hotkey detection
- `soundfile` - Audio file I/O
- `pyyaml` - Configuration

## Step 4: Download the Canary Model

Z_STT uses NVIDIA's Canary-1B-Flash model (~1.1GB). Download from HuggingFace:

### Option A: Using huggingface-cli

```bash
pip install huggingface_hub
huggingface-cli download nvidia/canary-1b-flash canary-1b-flash.nemo --local-dir ./
```

### Option B: Using Python

```python
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="nvidia/canary-1b-flash",
    filename="canary-1b-flash.nemo",
    local_dir="./"
)
```

### Option C: Manual download

1. Visit [nvidia/canary-1b-flash on HuggingFace](https://huggingface.co/nvidia/canary-1b-flash)
2. Download `canary-1b-flash.nemo`
3. Place it in the project directory

## Step 5: Configure Your Model Path

Edit `z_stt/config.yaml`:

```yaml
stt:
  model_path: "./canary-1b-flash.nemo"
  language: "en"
  punctuation: true
  use_gpu: false  # Set to true for GPU acceleration
```

If you placed the model elsewhere, update the path accordingly.

## Step 6: Test Components

Test each component individually before running the full app:

```bash
source venv/bin/activate

# Test microphone capture (records 3 seconds)
python -m z_stt --test-audio

# Test hotkey detection (press your configured hotkey)
python -m z_stt --test-hotkey

# Test text injection (focus a text field first)
python -m z_stt --test-inject "hello world"

# Test STT with an audio file
python -m z_stt --test-stt /path/to/audio.wav
```

## Step 7: Run the App

```bash
python -m z_stt
```

Or with a custom config:
```bash
python -m z_stt --config /path/to/config.yaml
```

Or override the model path:
```bash
python -m z_stt --model /path/to/model.nemo
```

## Usage

1. Run `python -m z_stt`
2. Wait for "Z_STT ready!" message
3. Hold your hotkey combo (default: **Ctrl+Meta/Super**)
4. Speak your text
5. Release the hotkey
6. Text appears in the active window

## GPU vs CPU Mode

By default, Z_STT runs on CPU (`use_gpu: false`). This works on any machine but is slower.

To enable GPU acceleration:
1. Ensure you have an NVIDIA GPU with 4GB+ VRAM
2. Set `use_gpu: true` in `z_stt/config.yaml`

GPU mode provides ~10x faster transcription.

## Troubleshooting

### "No keyboard device found"
- Make sure you're in the `input` group: `groups | grep input`
- Log out and back in after adding yourself to the group

### "Cannot access /dev/input/eventX"
- Same as above - need to be in `input` group

### "No text injection tool found"
- For Wayland: `sudo apt install wtype`
- For X11: `sudo apt install xdotool`

### "wtype error" or text not appearing
- Make sure you're running a Wayland session (check with `echo $XDG_SESSION_TYPE`)
- Some apps may not support wtype - try a different app
- For X11, use xdotool instead

### Model loading fails
- Verify the model path is correct
- Check you have enough RAM (8GB+ recommended for CPU mode)
- If using GPU, check you have enough VRAM (4GB+ recommended)
- Try running with `--verbose` for more details

### Audio level very low
- Check your microphone is working: `arecord -l`
- Adjust input volume in system settings

### Slow transcription
- Enable GPU mode by setting `use_gpu: true` in config
- Ensure CUDA is properly installed for your PyTorch version
