import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os


class TrainingDataset(Dataset):
    """Custom Dataset for loading time series data from CSV files with windowing.
    Window and stride parameters allow for overlapping segments. (50% overlap by default)
    """

    def __init__(self, folder, columns=None, n_files=0, window_size=128, stride=64):
        if columns is None:
            raise ValueError("Columns must be specified for the dataset.")

        self.columns = columns

        if n_files == 0:
            raise ValueError("n_files must be greater than 0.")

        self.samples = []

        files = [f for f in os.listdir(folder) if f.endswith(".csv")]

        if len(files) == 0:
            raise ValueError("No CSV files found in the specified folder.")

        if n_files > 0:
            # take random n_files from files
            files = np.random.choice(files, n_files, replace=False)
            files = list(files)

        params = {
            col: {
                "min": np.inf,
                "max": -np.inf,
                "q25": 0.0,
                "q50": 0.0,
                "q75": 0.0,
            }
            for col in columns
        }
        for fname in files:
            df = pd.read_csv(os.path.join(folder, fname))
            if not all(c in df.columns for c in columns):
                continue

            data = df[columns].values.astype(np.float32)

            # soft normalization (2nd and 98th percentiles)
            for i, col in enumerate(columns):
                p2 = np.percentile(data[:, i], 2)
                p25 = np.percentile(data[:, i], 25)
                p50 = np.percentile(data[:, i], 50)
                p75 = np.percentile(data[:, i], 75)
                p98 = np.percentile(data[:, i], 98)

                params[col]["min"] = min(params[col]["min"], p2)
                params[col]["max"] = max(params[col]["max"], p98)
                params[col]["q25"] = (
                    (params[col]["q25"] + p25) / 2 if params[col]["q25"] != 0 else p25
                )
                params[col]["q50"] = (
                    (params[col]["q50"] + p50) / 2 if params[col]["q50"] != 0 else p50
                )
                params[col]["q75"] = (
                    (params[col]["q75"] + p75) / 2 if params[col]["q75"] != 0 else p75
                )

            # Slice
            nWindows = (data.shape[0] - window_size) // stride + 1
            for w in range(nWindows):
                start = w * stride
                end = start + window_size
                window = data[start:end]
                self.samples.append(
                    window.T
                )  # Transpose to shape (features, time_steps)

        self.parameters = params

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retrieve raw window (3, 128)
        raw_tensor = torch.tensor(self.samples[idx], dtype=torch.float32)

        # CRITICAL FIX 2: Apply Normalization On-The-Fly
        # We map [min, max] -> [-1, 1]
        norm_tensor = torch.zeros_like(raw_tensor)

        for i, col in enumerate(self.columns):
            p_min = self.parameters[col]["min"]
            p_max = self.parameters[col]["max"]
            scale = p_max - p_min + 1e-6  # Avoid div/0

            # Formula: 2 * (x - min) / (max - min) - 1
            norm_tensor[i] = 2 * (raw_tensor[i] - p_min) / scale - 1

        return norm_tensor

    def getKnots(self):
        normalized_knots_list = []

        for col in self.columns:
            p = self.parameters[col]
            scale = p["max"] - p["min"] + 1e-6

            # CRITICAL FIX 3: Correct Math Formula
            # Transform the raw quartiles into the -1..1 space
            q25n = 2 * (p["q25"] - p["min"]) / scale - 1
            q50n = 2 * (p["q50"] - p["min"]) / scale - 1
            q75n = 2 * (p["q75"] - p["min"]) / scale - 1

            # Clip to ensure knots don't explode if distribution is weird
            q25n = np.clip(q25n, -0.95, 0.95)
            q50n = np.clip(q50n, -0.95, 0.95)
            q75n = np.clip(q75n, -0.95, 0.95)

            # Create the row: [-1, q25, q50, q75, 1]
            knots_c = [-1.0, q25n, q50n, q75n, 1.0]

            # Ensure sorted (Dataset glitches can sometimes make q25 > q50)
            knots_c.sort()

            normalized_knots_list.append(knots_c)

        # Returns shape (Channels, 5) -> (3, 5)
        return torch.tensor(np.array(normalized_knots_list), dtype=torch.float32)
