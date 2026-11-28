#!/bin/bash
# Quantum Kaggle — environment setup
set -e

echo "=== Installing Python dependencies ==="
pip3 install --break-system-packages kaggle scipy qualtran 2>&1 | tail -3

echo ""
echo "=== Setting up Kaggle API token ==="
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/kaggle.json" ]; then
    mkdir -p ~/.kaggle
    cp "$SCRIPT_DIR/kaggle.json" ~/.kaggle/kaggle.json
    chmod 600 ~/.kaggle/kaggle.json
    echo "Kaggle token configured!"
else
    echo "WARNING: kaggle.json not found in $SCRIPT_DIR"
    echo "Download it from kaggle.com -> Settings -> API -> Create New Token"
    echo "Place it in this folder and re-run this script."
    exit 1
fi

echo ""
echo "=== Accepting competition rules ==="
echo "NOTE: You must accept competition rules on kaggle.com first!"
echo "Visit: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules"
echo ""

echo "=== Downloading competition data (~3.7 GB) ==="
mkdir -p "$SCRIPT_DIR/data"
cd "$SCRIPT_DIR/data"
kaggle competitions download -c google-verifiable-quantum-circuit-compilation
echo ""
echo "=== Extracting data ==="
if [ -f "google-verifiable-quantum-circuit-compilation.zip" ]; then
    unzip -o google-verifiable-quantum-circuit-compilation.zip
    echo "Data extracted!"
else
    echo "Download may have failed. Check your token and competition rules acceptance."
fi

echo ""
echo "=== Setup complete! ==="
echo "Project structure:"
ls -la "$SCRIPT_DIR"
