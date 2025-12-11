import json
import torch
from tcn import TcnAutoencoder
from dataset import TrainingDataset
from torch.utils.data import DataLoader


def saveModel(model, params, path):
    torch.save(model.state_dict(), path + "tcn.pt")

    # convert np.float32 to native python float for json serialization
    columns = params.keys()
    for col in columns:
        for key in params[col]:
            params[col][key] = float(params[col][key])

    with open(path + "tcn_params.json", "w") as f:
        json.dump(params, f)


if __name__ == "__main__":

    folder = "dataset/"
    columns = ["Voltage_measured", "Current_measured", "Temperature_measured"]
    num_files = 100
    epochs = 50

    dataset = TrainingDataset(
        folder=folder, columns=columns, n_files=num_files, window_size=128, stride=64
    )

    print(f"Total samples in dataset: {len(dataset)}")
    print(f"Parameters for normalization: {dataset.parameters}")

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = TcnAutoencoder(
        inputDim=len(columns),
        hiddenCh=[32, 64, 128],
        embedDim=16,
        kernel_size=7,
        dilationBase=2,
        dropout=0.1,
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    print("Starting training...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in loader:
            batch = batch.to("cuda" if torch.cuda.is_available() else "cpu")

            # Fix dimensions if needed
            if batch.shape[1] == 128:
                batch = batch.permute(0, 2, 1)

            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    print("Training completed. Saving model...")
    saveModel(model, dataset.parameters, "model/")
