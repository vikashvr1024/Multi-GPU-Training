# train.py
from accelerate import Accelerator
import torch
from torch.utils.data import DataLoader, TensorDataset

def main():
    accelerator = Accelerator()
    device = accelerator.device

    accelerator.print("=================================")
    accelerator.print(f"Running on device: {device}")
    accelerator.print("Distributed training initialized")
    accelerator.print("=================================")

    # ----- Simple Model -----
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 10)
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ----- Dummy Dataset -----
    x = torch.randn(5000, 128)
    y = torch.randint(0, 10, (5000,))
    dataset = TensorDataset(x, y)

    dataloader = DataLoader(
        dataset,
        batch_size=16,   # small batch (GTX 1650 safe)
        shuffle=True
    )

    # ----- Prepare for Distributed Training -----
    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    # ----- Training Loop -----
    for epoch in range(5):
        total_loss = 0.0

        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()

            outputs = model(batch_x)
            loss = torch.nn.functional.cross_entropy(outputs, batch_y)

            accelerator.backward(loss)
            optimizer.step()

            total_loss += loss.item()

        accelerator.print(
            f"Epoch {epoch + 1} | Avg Loss: {total_loss / len(dataloader):.4f}"
        )

    accelerator.print("✅ Training completed successfully")

if __name__ == "__main__":
    main()