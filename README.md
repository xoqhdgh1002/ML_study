# ML Study - Machine Learning Playground

A flexible machine learning development environment for experimentation and learning. Based on patterns from [L1METML](https://github.com/jmduarte/L1METML) but designed for general-purpose ML exploration.

## Features

- 🧠 Multiple model architectures (MLP, CNN, LSTM, Autoencoder)
- 📊 Comprehensive data utilities (loading, preprocessing, normalization)
- 📈 Visualization tools (training history, predictions, ROC curves)
- 🎯 Custom loss functions (Focal Loss, Huber Loss, etc.)
- 🔄 Training utilities (callbacks, learning rate scheduling)
- 📓 Example Jupyter notebooks
- ⚙️ YAML-based configuration

## Directory Structure

```
ML_study/
├── configs/              # Configuration files
├── data/                 # Data directory
├── experiments/          # Experiment outputs
├── loss/                 # Custom loss functions
├── models/               # Model architectures
├── notebooks/            # Jupyter notebooks
├── utils/                # Utility functions
├── train.py              # Training script
├── environment.yml       # Conda environment
└── requirements.txt      # Pip requirements
```

## Quick Setup

```bash
cd ~/ML_study

# Option 1: Using conda
conda env create -f environment.yml
conda activate ml_study

# Option 2: Using the setup script
bash setup.sh

# Option 3: Using pip
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### Start with Jupyter Notebooks

```bash
jupyter lab
# Open notebooks/01_getting_started.ipynb
```

### Run Training Script

```bash
python train.py --help
```

See the full README content for detailed documentation on:
- Available models (MLP, CNN, LSTM, Autoencoder)
- Custom loss functions
- Data utilities
- Visualization tools
- Configuration management
- Experiment tracking

Happy learning! 🚀
