#!/bin/bash
# Setup FAANTRA dependencies on EC2 instance
# Run this from ~/faantra on the EC2 instance

set -e

echo "========================================="
echo "FAANTRA - EC2 Instance Setup"
echo "========================================="

# System packages
echo "Installing system packages..."
sudo apt-get update -y
sudo apt-get install -y ffmpeg git python3-pip python3-venv

# Verify GPU
echo "Verifying GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found"
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "✓ GPU OK"

# Create venv
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with CUDA (CUDA 12.1 compatible with Deep Learning AMI)
echo "Installing PyTorch with CUDA..."
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"

# Install remaining requirements
echo "Installing FAANTRA dependencies..."
pip install numpy scipy einops timm SoccerNet wandb tabulate pyzipper huggingface_hub

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "Next: run the pipeline"
echo "  bash .claude/skills/setup-aws-ec2/run_pipeline.sh"
