from matplotlib import gridspec
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
from tcn import TcnAutoencoder

# Config
MODEL_PATH = "model/tcn.pt"
CONFIG_PATH = "model/tcn_params.json"
DATA_FOLDER = "dataset"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config():
    """Load normalization params used during training"""
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"Config file {CONFIG_PATH} not found. Train first!")
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def preprocess_input(df, norm_params):
    """
    Normalize raw data using the EXACT parameters from training.
    Formula: 2 * (x - min) / (max - min) - 1
    """
    columns = ["Voltage_measured", "Current_measured", "Temperature_measured"]
    data = df[columns].values.astype(np.float32)

    norm_data = np.zeros_like(data)

    for i, col in enumerate(columns):
        p_min = norm_params[col]["min"]
        p_max = norm_params[col]["max"]
        scale = p_max - p_min
        if scale == 0:
            scale = 1.0

        # Normalize to -1..1
        norm_data[:, i] = 2 * (data[:, i] - p_min) / scale - 1

    # Convert to Tensor: (Length, Channels) -> (1, Channels, Length)
    tensor = torch.tensor(norm_data.T, dtype=torch.float32).unsqueeze(0)
    return tensor, data  # Return tensor for model, raw data for plotting


def denormalize_output(recon_tensor, norm_params):
    """
    Convert model output (-1..1) back to physical units (Volts, Amps, C).
    Formula: (x + 1) / 2 * (max - min) + min
    """
    # Tensor (1, 3, L) -> Numpy (L, 3)
    recon_np = recon_tensor.squeeze(0).cpu().numpy().T

    denorm_data = np.zeros_like(recon_np)
    columns = ["Voltage_measured", "Current_measured", "Temperature_measured"]

    for i, col in enumerate(columns):
        p_min = norm_params[col]["min"]
        p_max = norm_params[col]["max"]
        scale = p_max - p_min

        denorm_data[:, i] = (recon_np[:, i] + 1) / 2 * scale + p_min

    return denorm_data


def run_test():
    print(f"--- Running Inference on {DEVICE} ---")

    # 1. Load Config
    norm_params = load_config()
    print("Normalization parameters loaded.")

    # 2. Load Model
    model = TcnAutoencoder(
        inputDim=3,
        hiddenCh=[32, 64, 128],
        embedDim=16,
        kernel_size=7,
        dilationBase=2,
        dropout=0.0,
    ).to(DEVICE)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model {MODEL_PATH} not found.")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("Model loaded successfully.")

    # 3. Load a Random File
    files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]
    if not files:
        raise ValueError("No CSV files found.")

    files = files[500:520]

    required_columns = ["Voltage_measured", "Current_measured", "Temperature_measured"]
    labels = ["Voltage Error (V)", "Current Error (A)", "Temperature Error (°C)"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    results = []

    for _ in range(3):  # Try up to 3 files
        test_file = np.random.choice(files)
        df = pd.read_csv(os.path.join(DATA_FOLDER, test_file))
        if all(col in df.columns for col in required_columns):
            # 4. Preprocess
            input_tensor, original_data = preprocess_input(df, norm_params)
            input_tensor = input_tensor.to(DEVICE)
            # 5. Inference
            with torch.no_grad():
                # TCN is fully convolutional, so we can feed the WHOLE file at once
                # instead of windowing it, assuming you have GPU memory.
                # If OOM error, slice it. But for 1D data, it's usually fine.
                recon, latent = model(input_tensor)

            # 6. Post-process
            recon_data = denormalize_output(recon, norm_params)
            results.append((original_data, recon_data))

    # New Figure
    fig = plt.figure(figsize=(10, 8))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1.5], wspace=0.3)

    # 8. Visualization of residuals distribution
    # subplot left
    inner_left = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[0], hspace=0.4
    )
    axesResidual = [fig.add_subplot(inner_left[i]) for i in range(3)]
    for i, ax in enumerate(axesResidual):
        all_errors = []
        for original_data, recon_data in results:
            errors = original_data[:, i] - recon_data[:, i]
            all_errors.extend(errors)

        # scale frequency to percentage
        n, bins, patches = ax.hist(all_errors, bins=50, color=colors[i], alpha=0.7)
        total = sum(n)
        n = (n / total) * 100  # convert to percentage
        ax.cla()  # clear and re-plot with scaled frequency
        ax.hist(bins[:-1], bins, weights=n, color=colors[i], alpha=0.7)

        ax.set_ylabel("Frequency (%)")
        ax.set_title(labels[i])
        ax.set_xlabel("Error")
        # grid and minor ticks
        ax.grid(which="both", linestyle="--", linewidth=0.5)
        ax.minorticks_on()

    # 9. Show Plot
    # subplot right
    inner_right = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[1], hspace=0.4
    )
    axesRecon = [fig.add_subplot(inner_right[i]) for i in range(3)]
    # Plot sample and reconstruction
    for j, ax in enumerate(axesRecon):
        for sample_original, sample_recon in results:
            # Plot Original
            ax.plot(
                sample_original[:, j],
                color="#cccccc",
                alpha=0.8,
                label="Original",
                linewidth=1.5,
            )
            # Plot Reconstruction
            ax.plot(
                sample_recon[:, j],
                color="#333333",
                alpha=0.8,
                linestyle="--",
                label="Reconstruction",
                linewidth=1,
            )

        ax.set_title(f"Sample Reconstruction - {labels[j]}")
        ax.set_xlabel("Time Step")
        ax.set_ylabel(labels[j])
        ax.grid(which="both", linestyle="--", linewidth=0.5)
        ax.minorticks_on()

    plt.show()


if __name__ == "__main__":
    run_test()
