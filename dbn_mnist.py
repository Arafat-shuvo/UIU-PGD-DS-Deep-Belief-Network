"""
Deep Belief Network (DBN) using PyTorch
Dataset: MNIST
Architecture: RBM 784->512->256->128, classifier 128->10

Run:
    pip install torch torchvision matplotlib tqdm
    python dbn_mnist.py

Educational Bernoulli-RBM implementation using CD-k pretraining,
followed by supervised fine-tuning of the stacked network.
"""

import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RBM(nn.Module):
    """Bernoulli Restricted Boltzmann Machine trained with CD-k."""

    def __init__(self, n_visible: int, n_hidden: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)
        self.v_bias = nn.Parameter(torch.zeros(n_visible))
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))

    def sample_hidden(self, visible: torch.Tensor):
        probabilities = torch.sigmoid(visible @ self.W + self.h_bias)
        samples = torch.bernoulli(probabilities)
        return probabilities, samples

    def sample_visible(self, hidden: torch.Tensor):
        probabilities = torch.sigmoid(hidden @ self.W.T + self.v_bias)
        samples = torch.bernoulli(probabilities)
        return probabilities, samples

    @torch.no_grad()
    def contrastive_divergence(
        self, visible: torch.Tensor, learning_rate: float = 0.01, k: int = 1
    ) -> None:
        batch_size = visible.size(0)
        positive_hidden_prob, _ = self.sample_hidden(visible)
        negative_visible = visible

        for _ in range(k):
            _, negative_hidden_sample = self.sample_hidden(negative_visible)
            _, negative_visible = self.sample_visible(negative_hidden_sample)

        negative_hidden_prob, _ = self.sample_hidden(negative_visible)

        self.W.add_(
            learning_rate
            * (
                visible.T @ positive_hidden_prob
                - negative_visible.T @ negative_hidden_prob
            )
            / batch_size
        )
        self.v_bias.add_(
            learning_rate * (visible - negative_visible).mean(dim=0)
        )
        self.h_bias.add_(
            learning_rate
            * (positive_hidden_prob - negative_hidden_prob).mean(dim=0)
        )

    @torch.no_grad()
    def transform(self, visible: torch.Tensor) -> torch.Tensor:
        hidden_probabilities, _ = self.sample_hidden(visible)
        return hidden_probabilities


def train_rbm(
    rbm: RBM,
    data: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    cd_k: int,
    layer_name: str,
) -> None:
    loader = DataLoader(
        TensorDataset(data), batch_size=batch_size, shuffle=True, drop_last=False
    )
    rbm.train()

    for epoch in range(epochs):
        total_reconstruction_error = 0.0
        total_samples = 0

        for (batch,) in loader:
            batch = batch.to(device)
            rbm.contrastive_divergence(batch, learning_rate, cd_k)

            with torch.no_grad():
                hidden_probabilities = rbm.transform(batch)
                reconstruction, _ = rbm.sample_visible(hidden_probabilities)
                batch_error = F.mse_loss(reconstruction, batch, reduction="sum")

            total_reconstruction_error += batch_error.item()
            total_samples += batch.size(0)

        mean_error = total_reconstruction_error / total_samples
        print(
            f"{layer_name} | Epoch {epoch + 1:02d}/{epochs:02d} "
            f"| Reconstruction MSE: {mean_error:.6f}"
        )


class DBN(nn.Module):
    """Stacked RBM encoder with a supervised classification head."""

    def __init__(self, rbm1: RBM, rbm2: RBM, rbm3: RBM):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.classifier = nn.Linear(128, 10)

        with torch.no_grad():
            self.fc1.weight.copy_(rbm1.W.T)
            self.fc1.bias.copy_(rbm1.h_bias)
            self.fc2.weight.copy_(rbm2.W.T)
            self.fc2.bias.copy_(rbm2.h_bias)
            self.fc3.weight.copy_(rbm3.W.T)
            self.fc3.bias.copy_(rbm3.h_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return self.classifier(x)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train a DBN on MNIST with PyTorch.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--rbm-learning-rate", type=float, default=0.01)
    parser.add_argument("--cd-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.pretrain_epochs < 1 or args.finetune_epochs < 1:
        parser.error("Epoch counts must be at least 1.")
    if args.cd_k < 1:
        parser.error("--cd-k must be at least 1.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=args.data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=args.data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    train_pixels = train_dataset.data.float().view(-1, 784) / 255.0

    print("\n[1/3] Unsupervised layer-wise RBM pretraining")
    rbm1 = RBM(784, 512).to(device)
    train_rbm(
        rbm1, train_pixels, device, args.pretrain_epochs, args.batch_size,
        args.rbm_learning_rate, args.cd_k, "RBM 1 (784->512)"
    )

    with torch.no_grad():
        h1 = rbm1.transform(train_pixels.to(device)).cpu()

    rbm2 = RBM(512, 256).to(device)
    train_rbm(
        rbm2, h1, device, args.pretrain_epochs, args.batch_size,
        args.rbm_learning_rate, args.cd_k, "RBM 2 (512->256)"
    )

    with torch.no_grad():
        h2 = rbm2.transform(h1.to(device)).cpu()

    rbm3 = RBM(256, 128).to(device)
    train_rbm(
        rbm3, h2, device, args.pretrain_epochs, args.batch_size,
        args.rbm_learning_rate, args.cd_k, "RBM 3 (256->128)"
    )

    print("\n[2/3] Build DBN and supervised fine-tuning")
    model = DBN(rbm1, rbm2, rbm3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.finetune_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        print(
            f"Fine-tune | Epoch {epoch + 1:02d}/{args.finetune_epochs:02d} "
            f"| Loss: {running_loss / total:.4f} "
            f"| Train accuracy: {100.0 * correct / total:.2f}%"
        )

    print("\n[3/3] Test evaluation")
    test_loss, test_accuracy = evaluate(model, test_loader, device)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "dbn_mnist.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "test_accuracy": test_accuracy,
            "architecture": [784, 512, 256, 128, 10],
            "seed": args.seed,
        },
        checkpoint_path,
    )
    print(f"Saved model checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
