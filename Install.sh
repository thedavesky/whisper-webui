#!/bin/bash

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

source venv/bin/activate

python -m pip install -U pip
# The Whisper fork's setup.py imports pkg_resources, removed in setuptools 81
echo 'setuptools<81' > venv/build-constraints.txt
export PIP_BUILD_CONSTRAINT=venv/build-constraints.txt
pip install -r requirements.txt && echo "Requirements installed successfully." || {
    echo ""
    echo "Requirements installation failed. Please remove the venv folder and run the script again."
    deactivate
    exit 1
}

deactivate
