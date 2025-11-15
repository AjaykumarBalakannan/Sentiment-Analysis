# Comparative Analysis of RNN Architectures for Sentiment Classification

This project implements and evaluates multiple Recurrent Neural Network (RNN) architectures for sentiment classification on the IMDb Movie Review Dataset.

## Project Overview

The project systematically compares different RNN architectures (RNN, LSTM, Bidirectional LSTM) with various configurations:
- **Architectures**: RNN, LSTM, Bidirectional LSTM
- **Activation Functions**: Sigmoid, ReLU, Tanh
- **Optimizers**: Adam, SGD, RMSprop
- **Sequence Lengths**: 25, 50, 100 words
- **Gradient Clipping**: With and without gradient clipping

## Project Structure

```
├── data/                  # Dataset directory (IMDb dataset will be stored here)
├── src/
│   ├── __init__.py
│   ├── preprocess.py      # Data preprocessing and loading
│   ├── models.py          # RNN model architectures
│   ├── train.py           # Training scripts
│   ├── evaluate.py        # Evaluation scripts
│   └── utils.py           # Utility functions (plotting, metrics, etc.)
├── results/
│   ├── metrics.csv        # Results summary (generated)
│   └── plots/             # Generated plots (generated)
├── main.py                # Main script to run all experiments
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Setup Instructions

### Prerequisites

- **Python 3.7 or higher** (Python 3.8+ recommended)
- **pip package manager** (usually comes with Python)
- **~2-4 GB free disk space** (for dependencies and results)
- **IMDb Movie Review Dataset CSV file** (see Dataset section below)

### Installation Steps

#### Step 1: Navigate to Project Directory
```bash
cd "RNN Architecture"
```

#### Step 2: Virtual Environment (Recommended but Optional)

**Option A: Using Virtual Environment (Recommended)**
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

**Option B: Without Virtual Environment**
You can install packages directly to your system Python, but this is **not recommended** as it may cause conflicts with other projects.

#### Step 3: Install Dependencies

**If using virtual environment:**
```bash
# Make sure venv is activated (you should see (venv) in your terminal)
pip install --upgrade pip
pip install -r requirements.txt
```

**If NOT using virtual environment:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Required packages:**
- torch>=1.9.0 (PyTorch for deep learning)
- numpy>=1.21.0 (Numerical computing)
- pandas>=1.3.0 (Data manipulation)
- scikit-learn>=1.0.0 (Machine learning utilities)
- matplotlib>=3.4.0 (Plotting)
- tqdm>=4.62.0 (Progress bars)

#### Step 4: Prepare Dataset

1. **Place the IMDb dataset CSV file** in the `data/` directory
   - File should be named something like `IMDB Dataset 3.csv` (any CSV file in `data/` will work)
   
2. **CSV file requirements:**
   - Must have a `review` column (text reviews)
   - Must have a `sentiment` column (values: 'positive'/'negative' or 'pos'/'neg')
   - The script will automatically:
     - Split data into 50/50 train/test sets (25,000 each)
     - Preprocess text (lowercase, remove punctuation)
     - Build vocabulary (top 10,000 words)
     - Convert to sequences

3. **Verify dataset:**
   ```bash
   ls data/*.csv
   # Should show your CSV file
   ```

#### Step 5: Verify Installation

Check that all dependencies are installed:
```bash
python -c "import torch, numpy, pandas, sklearn, matplotlib, tqdm; print('✓ All dependencies installed!')"
```

## Usage

### Running All Experiments

The number of experiments can be adjusted based on your hardware capabilities:

**Balanced Mode (29 experiments)** - RECOMMENDED, good balance:
```bash
python main.py --epochs 10
```

**Reduced Mode (13 experiments)** - For limited compute hardware:
```bash
python main.py --epochs 10 --mode reduced
```

**Comprehensive Mode (33 experiments)** - For thorough analysis with good compute:
```bash
python main.py --epochs 10 --mode comprehensive
```

**Quick Test Mode (1 experiment)** - For setup verification:
```bash
python main.py --quick-test
```

With custom options:

```bash
# Run with custom number of epochs
python main.py --epochs 5

# Run reduced experiments with fewer epochs
python main.py --epochs 5 --mode reduced
```

**What happens when you run:**
1. ✅ Loads and preprocesses the IMDb dataset (creates vocabulary, tokenizes text)
2. ✅ Prepares datasets for each unique sequence length (25, 50, 100)
3. ✅ Runs experiments systematically (one at a time)
4. ✅ For each experiment:
   - Creates model with specified configuration
   - Trains for specified number of epochs
   - Evaluates on test set
   - Records accuracy, F1-score, and training time
5. ✅ Generates `results/metrics.csv` with all results
6. ✅ Creates visualization plots in `results/plots/`
7. ✅ Prints summary statistics (best/worst models, averages)

**Progress tracking:**
- Each experiment shows progress bars for training and evaluation
- You'll see: `Experiment X/29` with current configuration
- After each experiment: Accuracy, F1-score, and epoch time are displayed

### Expected Runtime

**Runtime depends on your hardware (CPU/GPU) and number of experiments:**

| Mode | Experiments | Avg Time per Experiment | Total Estimated Time |
|------|-------------|------------------------|---------------------|
| **Quick Test** | 1 | ~2-3 minutes | **5-10 minutes** |
| **Reduced** | 13 | ~3-5 minutes | **1-2 hours** |
| **Balanced** | 29 | ~3-5 minutes | **2-4 hours** |
| **Comprehensive** | 33 | ~3-5 minutes | **3-5 hours** |

**Note:** 
- Times are for **CPU-only** execution (10 epochs per experiment)
- If you have **GPU (CUDA)**, runtime will be significantly faster (2-5x speedup)
- The code automatically detects and uses GPU if available
- Actual runtime varies based on:
  - CPU/GPU performance
  - Sequence length (25 is faster than 100)
  - Model architecture (RNN is faster than Bidirectional LSTM)

**Example:** On a modern CPU (8 cores), the balanced mode (29 experiments) typically takes **2-4 hours** total.

**Tip:** The professor clarified that 10-15 experiments are completely fine if your hardware can only manage that. The balanced mode (29 experiments) provides a good middle ground for meaningful insights.

### Running Individual Components

You can also import and use individual components:

```python
from src.preprocess import prepare_datasets
from src.models import create_model
from src.train import train_model, evaluate_model

# Prepare datasets
train_loader, test_loader, tokenizer, vocab_size = prepare_datasets(
    data_dir='data',
    vocab_size=10000,
    max_length=50,
    batch_size=32
)

# Create model
model = create_model(
    vocab_size=vocab_size,
    model_type='LSTM',
    activation='tanh',
    bidirectional=False
)

# Train and evaluate
history = train_model(model, train_loader, test_loader, num_epochs=10)
metrics = evaluate_model(model, test_loader)
```

## Output Files

After running experiments, the following files will be generated in the `results/` directory:

### 1. Results CSV File
**File:** `results/metrics.csv`

**Contents:** Complete table with all experiment results (29 rows for balanced mode)

**Columns:**
- `Model` - Architecture type (RNN, LSTM, BidirectionalLSTM)
- `Activation` - Activation function (sigmoid, relu, tanh)
- `Optimizer` - Optimizer used (Adam, SGD, RMSprop)
- `Seq Length` - Sequence length (25, 50, 100)
- `Grad Clipping` - Whether gradient clipping was used (Yes/No)
- `Accuracy` - Test accuracy (0.0 to 1.0)
- `F1` - F1-score (macro average, 0.0 to 1.0)
- `Epoch Time (s)` - Average training time per epoch in seconds

**Usage:** Open in Excel, Google Sheets, or any CSV viewer to analyze results.

### 2. Visualization Plots

**File 1:** `results/plots/accuracy_f1_vs_sequence_length.png`
- **Description:** Two-panel plot showing:
  - Left: Accuracy vs Sequence Length for each architecture
  - Right: F1-Score vs Sequence Length for each architecture
- **Purpose:** Compare how different architectures perform across sequence lengths
- **Format:** High-resolution PNG (300 DPI) suitable for reports

**File 2:** `results/plots/training_loss_vs_epochs.png`
- **Description:** Training loss curves comparing:
  - Best performing model (lowest final loss)
  - Worst performing model (highest final loss)
- **Purpose:** Visualize training stability and convergence
- **Format:** High-resolution PNG (300 DPI) suitable for reports

### 3. Console Output

When running experiments, you'll see:
- Hardware information (CPU/GPU, memory)
- Progress for each experiment
- Final accuracy, F1-score, and epoch time for each run
- Summary statistics at the end

**Note:** All results are automatically saved. You can stop and restart experiments - results will be preserved in `results/metrics.csv`.

## Model Configuration

All models use the following fixed hyperparameters:
- **Embedding dimension**: 100
- **Hidden size**: 64
- **Number of layers**: 2
- **Dropout rate**: 0.3
- **Batch size**: 32
- **Learning rate**: 0.001 (default for Adam, may vary for other optimizers)
- **Loss function**: Binary Cross-Entropy
- **Output activation**: Sigmoid (for binary classification)

## Experimental Setup

The experiments follow a systematic approach where one factor is varied at a time while keeping others fixed:

1. **Architecture Comparison**: Test RNN, LSTM, and Bidirectional LSTM with fixed activation (tanh), optimizer (Adam), and all sequence lengths.

2. **Activation Function Comparison**: Test sigmoid, ReLU, and tanh with LSTM architecture, fixed optimizer (Adam), and all sequence lengths.

3. **Optimizer Comparison**: Test Adam, SGD, and RMSprop with LSTM architecture, fixed activation (tanh), and all sequence lengths.

4. **Gradient Clipping Comparison**: Test with and without gradient clipping (clip value: 1.0) with LSTM, fixed activation (tanh), optimizer (Adam), and all sequence lengths.

## Reproducibility

Random seeds are fixed for reproducibility:
- PyTorch: 42
- NumPy: 42
- Python random: 42

The hardware information is automatically logged when running experiments.

## Results Interpretation

The generated results allow you to:
1. Compare model architectures (RNN vs LSTM vs Bidirectional LSTM)
2. Analyze the effect of different activation functions
3. Evaluate optimizer performance
4. Understand the impact of sequence length on model performance
5. Assess the effect of gradient clipping on training stability

## Complete Execution Guide

### Quick Start (Recommended)

```bash
# 1. Activate virtual environment (if using one)
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate     # Windows

# 2. Run balanced mode experiments (29 experiments, ~2-4 hours)
python main.py --epochs 10

# 3. Wait for completion - results will be saved automatically
# 4. Check results/metrics.csv and results/plots/ for outputs
```

### Full Execution Workflow

1. **Setup (One-time):**
   ```bash
   # Create and activate venv (optional but recommended)
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   
   # Install dependencies
   pip install -r requirements.txt
   
   # Verify dataset is in data/ directory
   ls data/*.csv
   ```

2. **Run Experiments:**
   ```bash
   # Balanced mode (29 experiments) - RECOMMENDED
   python main.py --epochs 10
   
   # OR reduced mode (13 experiments) for faster execution
   python main.py --epochs 10 --mode reduced
   ```

3. **Monitor Progress:**
   - Watch console output for experiment progress
   - Each experiment shows: Model, Activation, Optimizer, Seq Length, Grad Clipping
   - After each: Accuracy, F1-score, Epoch Time
   - Final summary shows best/worst configurations

4. **Access Results:**
   ```bash
   # View results CSV
   cat results/metrics.csv
   # OR open in Excel/Google Sheets
   
   # View plots
   open results/plots/accuracy_f1_vs_sequence_length.png
   open results/plots/training_loss_vs_epochs.png
   ```

## Troubleshooting

### Dataset Loading Issues

**Problem:** `FileNotFoundError` or `No CSV files found`

**Solutions:**
1. Ensure CSV file is in `data/` directory:
   ```bash
   ls data/*.csv
   ```
2. Check CSV has required columns:
   ```bash
   python -c "import pandas as pd; df=pd.read_csv('data/IMDB Dataset 3.csv'); print(df.columns.tolist())"
   ```
   Should show: `['review', 'sentiment']` or similar
3. Verify sentiment values are 'positive'/'negative' or 'pos'/'neg'
4. Install pandas if missing: `pip install pandas`

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'torch'`

**Solutions:**
1. Make sure virtual environment is activated (if using one):
   ```bash
   source venv/bin/activate  # You should see (venv) in prompt
   ```
2. Reinstall dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. If using system Python, ensure you have write permissions

### Memory Issues

**Problem:** Out of memory errors during training

**Solutions:**
1. Reduce batch size (edit `main.py` or `src/preprocess.py`)
2. Use reduced mode: `python main.py --mode reduced --epochs 5`
3. Close other applications to free RAM
4. Use shorter sequence lengths (25 instead of 100)

### Long Runtime

**Problem:** Experiments taking too long

**Solutions:**
1. Use reduced mode: `python main.py --mode reduced --epochs 5`
2. Reduce epochs: `python main.py --epochs 5`
3. Use GPU if available (code auto-detects CUDA)
4. Run overnight or in background

### Virtual Environment Issues

**Problem:** Can't activate venv or packages not found

**Solutions:**
1. **Create venv fresh:**
   ```bash
   rm -rf venv  # Remove old venv
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Or install without venv:**
   ```bash
   # Install directly to system Python (not recommended)
   pip install -r requirements.txt
   python main.py --epochs 10
   ```

### Results Not Generated

**Problem:** No `results/metrics.csv` after running

**Solutions:**
1. Check if experiments completed (look for "Experiments completed successfully!")
2. Verify `results/` directory exists:
   ```bash
   mkdir -p results/plots
   ```
3. Check console for error messages
4. Ensure you have write permissions in project directory

## Additional Information

### Hardware Requirements

- **Minimum:** 4 GB RAM, dual-core CPU
- **Recommended:** 8+ GB RAM, quad-core+ CPU
- **Optimal:** 16+ GB RAM, 8+ cores, GPU (CUDA-compatible)

### System Compatibility

- ✅ **macOS** (tested)
- ✅ **Linux** (tested)
- ✅ **Windows** (should work, use `venv\Scripts\activate`)

### Project Dependencies Summary

All dependencies are listed in `requirements.txt`:
- **torch** - Deep learning framework
- **numpy** - Numerical computing
- **pandas** - Data manipulation
- **scikit-learn** - ML utilities (for metrics)
- **matplotlib** - Plotting
- **tqdm** - Progress bars

**Total size:** ~2-3 GB (mostly PyTorch)

### Getting Help

If you encounter issues:
1. Check the error message carefully
2. Verify all prerequisites are met
3. Ensure dataset is correctly formatted
4. Try running with `--mode reduced --epochs 2` for quick test
5. Check that all dependencies are installed: `pip list`



