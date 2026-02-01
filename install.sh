#!/bin/bash
# Z_STT Installation Script

set -e

echo "=== Z_STT Installation ==="
echo

# Check Python version
python_version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python version: $python_version"

# Check if python3 >= 3.10
if python3 -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "Python version OK"
else
    echo "Error: Python 3.10+ required"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo
echo "=== Installation Complete ==="
echo
echo "Next steps:"
echo "1. Download the Canary model (see README.md)"
echo "2. Update model path in z_stt/config.yaml"
echo "3. Add yourself to the input group: sudo usermod -a -G input \$USER"
echo "4. Install wtype: sudo apt install wtype libportaudio2"
echo "5. Log out and back in for group changes"
echo "6. Test: source venv/bin/activate && python -m z_stt --test-audio"
echo
