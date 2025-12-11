# TCN Autoencoder

A PyTorch-based Temporal Convolutional Network (TCN) autoencoder for time series anomaly detection and representation learning.

Algoithm is tested on NASA battery dataset but can be adapted to other time series data.

## Features

- **Custom Dataset Loader:** Loads and normalizes time series CSV data with windowing and overlap.
- **TCN Autoencoder Model:** Deep 1D convolutional encoder-decoder with causal convolutions.
- **Training Pipeline:** Easily train on your own dataset, with normalization parameters saved for reproducible inference.
- **Inference & Anomaly Scoring:** Evaluate new data and compute anomaly scores using the trained model.

## Project Structure

```
.
├── dataset.py         # Custom PyTorch Dataset for windowed time series
├── tcn.py             # TCN Autoencoder model definition
├── train.py           # Training script
├── inference_test.py  # Inference and anomaly detection example
├── model/             # Saved models and normalization parameters
└── dataset/           # Folder for your CSV time series files
```

## Getting Started

### 1. Prepare Data

- Place your CSV files in the `dataset/` folder.
- Each file should contain columns: `Voltage_measured`, `Current_measured`, `Temperature_measured`.

### 2. Train the Model

```bash
python train.py
```

- Adjust parameters in `train.py` as needed (number of files, epochs, etc.).
- Model and normalization parameters are saved in `model/`.

### 3. Inference & Anomaly Detection

```bash
python inference_test.py
```

- Loads the trained model and normalization parameters.
- Processes new data and computes anomaly scores.

## Customization

- **Model Architecture:** Modify `tcn.py` for different TCN depths, kernel sizes, or embedding dimensions.
- **Dataset Columns:** Change the `columns` list in `train.py` and `inference_test.py` to match your data.

## Requirements

- Python 3.7+
- PyTorch
- numpy, pandas, matplotlib

Install dependencies:

```bash
pip install torch numpy pandas matplotlib
```
