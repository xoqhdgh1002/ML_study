#!/bin/bash

# ML Study Environment Setup Script

echo "======================================"
echo "ML Study Environment Setup"
echo "======================================"
echo ""

# Check if conda is available
if command -v conda &> /dev/null
then
    echo "✓ Conda found"
    echo ""
    echo "Creating conda environment from environment.yml..."
    conda env create -f environment.yml

    echo ""
    echo "======================================"
    echo "Setup Complete!"
    echo "======================================"
    echo ""
    echo "To activate the environment, run:"
    echo "  conda activate ml_study"
    echo ""
    echo "Then start exploring:"
    echo "  jupyter lab"
    echo "  # or"
    echo "  python train.py --help"
    echo ""
else
    echo "⚠ Conda not found. Using pip instead..."
    echo ""

    # Create virtual environment
    echo "Creating virtual environment..."
    python3 -m venv venv

    # Activate virtual environment
    echo "Activating virtual environment..."
    source venv/bin/activate

    # Install requirements
    echo "Installing requirements..."
    pip install --upgrade pip
    pip install -r requirements.txt

    echo ""
    echo "======================================"
    echo "Setup Complete!"
    echo "======================================"
    echo ""
    echo "To activate the environment, run:"
    echo "  source venv/bin/activate"
    echo ""
    echo "Then start exploring:"
    echo "  jupyter lab"
    echo "  # or"
    echo "  python train.py --help"
    echo ""
fi

# Create necessary directories
echo "Creating data and experiment directories..."
mkdir -p data experiments
touch data/.gitkeep
touch experiments/.gitkeep

echo "✓ Setup script completed successfully!"
