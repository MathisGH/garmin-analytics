"""
model_autoencoder.py -- autoencoder architecture and training script for daily anomaly detection.

Goal: learn to reconstruct a normalized day (288 time steps x 4 channels). A day that
is reconstructed badly (high error) is an anomaly candidate.

How: GarminDataset wraps the day arrays for PyTorch; Autoencoder is a fully connected
network (1152 -> 128 -> 16 -> 128 -> 1152). Run as a script, it trains 5 seeds for 40
epochs on the train split of dataset_normalized_MODEL_VERSION.npz and logs parameters, losses and
weights in MLflow (experiment "autoencoder", tag version=MODEL_VERSION, see config.py to see the current version).
"""

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.anomaly.config import DATASET_PATH, MODEL_VERSION

N_EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.01
SEEDS = 5

class GarminDataset(torch.utils.data.Dataset):
    """One item = one day, as a float32 tensor of shape (288, 4)."""
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __len__(self) -> int:
        return len(self.array)
    
    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.array[index])


class Autoencoder(torch.nn.Module):
    """Compress a day (1152 values) to 16 numbers, then reconstruct it."""
    def __init__(self):
        super().__init__()
        self.encodeur = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(1152, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, 16)
                )
        self.decodeur = torch.nn.Sequential(
                    torch.nn.Linear(16, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, 1152)
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct x. Input and output shape: (batch, 288, 4)."""
        embedding = self.encodeur(x)
        decoded = self.decodeur(embedding)
        result = decoded.view(-1, 288, 4)
        return result


if __name__ == "__main__":
    data = np.load(DATASET_PATH)
    train_array = data["train"]
    eval_array = data["val"]
    dates_val = data["dates_val"]

    n_train_days = len(train_array)
    val_start = dates_val[0]

    mlflow.set_tracking_uri("sqlite:///mlflow.db") # mlflow ui --backend-store-uri sqlite:///mlflow.db
    mlflow.set_experiment("autoencoder")

    train_dataset = GarminDataset(train_array)
    eval_dataset = GarminDataset(eval_array)

    train_dataloader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=BATCH_SIZE) # no shuffle needed for evaluation

    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = Autoencoder()
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        with mlflow.start_run():
            mlflow.set_tag("version", MODEL_VERSION)
            mlflow.log_params({
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "n_epochs": N_EPOCHS,
                "seed": seed,
                "n_train_days": n_train_days,
                "val_start": str(val_start)
            })
            # Model training
            for epoch in range(N_EPOCHS):
                total_loss = 0
                for batch in train_dataloader:
                    optimizer.zero_grad()
                    output = model(batch)
                    loss = loss_fn(batch, output)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                train_loss = total_loss / len(train_dataloader)

                # Model evaluation
                model.eval()
                with torch.no_grad():
                    eval_loss = 0
                    for batch in eval_dataloader:
                        output = model(batch)
                        loss  = loss_fn(batch, output)
                        eval_loss += loss.item()
                eval_loss = eval_loss / len(eval_dataloader)

                print(f"eval loss -> {eval_loss}, and train loss -> {train_loss}")

                model.train()

                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("eval_loss", eval_loss, step=epoch)

            mlflow.pytorch.log_state_dict(model.state_dict(), artifact_path="model_state_dict")