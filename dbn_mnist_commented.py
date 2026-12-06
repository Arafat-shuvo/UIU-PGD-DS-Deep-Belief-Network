"""
===============================================================================
DEEP BELIEF NETWORK (DBN) WITH PYTORCH - FULLY COMMENTED VERSION
===============================================================================

Project:
    Deep Belief Network (DBN) for MNIST handwritten digit classification.

Architecture:
    Input (784) -> RBM 1 (512) -> RBM 2 (256) -> RBM 3 (128) -> Classifier (10)

Main concepts:
    1. Restricted Boltzmann Machine (RBM)
    2. Contrastive Divergence (CD-k)
    3. Unsupervised layer-wise pre-training
    4. Supervised fine-tuning using backpropagation
    5. Model evaluation and checkpoint saving

Install dependencies:
    pip install torch torchvision matplotlib tqdm

Run:
    python dbn_mnist_commented.py

Optional run:
    python dbn_mnist_commented.py --pretrain-epochs 5 --finetune-epochs 5

Note:
    This is an educational Bernoulli-RBM implementation. MNIST pixels are
    scaled to [0, 1]. The RBMs are pretrained one at a time, then their
    learned weights initialize the DBN classifier.
===============================================================================
"""

# -----------------------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# -----------------------------------------------------------------------------

import argparse                 # Reads optional settings from the command line.
import random                   # Helps make experiments reproducible.
from pathlib import Path        # Creates output folders and file paths.

import torch                    # Main PyTorch library.
import torch.nn as nn            # Neural-network layers and model base class.
import torch.nn.functional as F  # Functions such as sigmoid and MSE loss.

from torch.utils.data import DataLoader, TensorDataset
# DataLoader creates mini-batches; TensorDataset wraps feature tensors.

from torchvision import datasets, transforms
# torchvision provides the MNIST dataset and image transformations.


# -----------------------------------------------------------------------------
# 2. REPRODUCIBILITY
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set random seeds to make repeated runs more reproducible."""
    random.seed(seed)                 # Seed Python's random generator.
    torch.manual_seed(seed)           # Seed PyTorch CPU operations.

    if torch.cuda.is_available():     # Check whether an NVIDIA GPU is available.
        torch.cuda.manual_seed_all(seed)  # Seed all CUDA devices.


# -----------------------------------------------------------------------------
# 3. RESTRICTED BOLTZMANN MACHINE (RBM)
# -----------------------------------------------------------------------------

class RBM(nn.Module):
    """
    Bernoulli Restricted Boltzmann Machine.

    Visible layer: receives the input data.
    Hidden layer: learns useful representations of the input.
    There are no connections between neurons in the same layer.

    Args:
        n_visible: Number of visible/input units.
        n_hidden: Number of hidden units.
    """

    def __init__(self, n_visible: int, n_hidden: int):
        super().__init__()  # Initialize the parent PyTorch module.

        # Weight matrix connecting visible and hidden units.
        # Shape: (number of visible units, number of hidden units).
        self.W = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)

        # Bias vectors for visible and hidden units.
        self.v_bias = nn.Parameter(torch.zeros(n_visible))
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))

    # -------------------------------------------------------------------------
    # 3.1 VISIBLE-TO-HIDDEN PASS
    # -------------------------------------------------------------------------

    def sample_hidden(self, visible: torch.Tensor):
        """
        Calculate hidden-unit probabilities and sample binary hidden states.

        Formula:
            P(h=1 | v) = sigmoid(vW + hidden_bias)

        Returns:
            Hidden activation probabilities and sampled binary states.
        """
        # Calculate activation probabilities for hidden units.
        probabilities = torch.sigmoid(visible @ self.W + self.h_bias)

        # Sample 0 or 1 from each hidden-unit probability.
        samples = torch.bernoulli(probabilities)

        return probabilities, samples

    # -------------------------------------------------------------------------
    # 3.2 HIDDEN-TO-VISIBLE PASS
    # -------------------------------------------------------------------------

    def sample_visible(self, hidden: torch.Tensor):
        """
        Reconstruct visible units from hidden states.

        Formula:
            P(v=1 | h) = sigmoid(hW^T + visible_bias)

        Returns:
            Reconstructed visible probabilities and sampled visible states.
        """
        # Use the transposed weight matrix to reconstruct visible units.
        probabilities = torch.sigmoid(hidden @ self.W.T + self.v_bias)

        # Sample reconstructed visible states.
        samples = torch.bernoulli(probabilities)

        return probabilities, samples

    # -------------------------------------------------------------------------
    # 3.3 CONTRASTIVE DIVERGENCE (CD-k)
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def contrastive_divergence(
        self,
        visible: torch.Tensor,
        learning_rate: float = 0.01,
        k: int = 1
    ) -> None:
        """
        Update RBM parameters using Contrastive Divergence.

        Positive phase:
            Use real input data to estimate data-dependent associations.

        Negative phase:
            Reconstruct data using Gibbs sampling and estimate model
            associations.

        Approximate update:
            W += learning_rate * (positive_association - negative_association)

        Parameters are updated manually, so autograd is disabled here.
        """
        batch_size = visible.size(0)  # Number of samples in this mini-batch.

        # POSITIVE PHASE: hidden probabilities from real training examples.
        positive_hidden_prob, _ = self.sample_hidden(visible)

        # Start the Gibbs sampling chain from the real input.
        negative_visible = visible

        # GIBBS SAMPLING: repeat hidden-to-visible and visible-to-hidden steps.
        for _ in range(k):
            # Sample hidden states from the current visible states.
            _, negative_hidden_sample = self.sample_hidden(negative_visible)

            # Reconstruct visible states from sampled hidden states.
            _, negative_visible = self.sample_visible(negative_hidden_sample)

        # Hidden probabilities for the final reconstructed data.
        negative_hidden_prob, _ = self.sample_hidden(negative_visible)

        # Positive association: real visible data with hidden probabilities.
        positive_association = visible.T @ positive_hidden_prob

        # Negative association: reconstructed visible data with hidden probs.
        negative_association = negative_visible.T @ negative_hidden_prob

        # Update weights using the CD-k approximation.
        self.W.add_(
            learning_rate
            * (positive_association - negative_association)
            / batch_size
        )

        # Update visible bias using real minus reconstructed visible values.
        self.v_bias.add_(
            learning_rate * (visible - negative_visible).mean(dim=0)
        )

        # Update hidden bias using positive minus negative hidden probabilities.
        self.h_bias.add_(
            learning_rate
            * (positive_hidden_prob - negative_hidden_prob).mean(dim=0)
        )

    # -------------------------------------------------------------------------
    # 3.4 FEATURE TRANSFORMATION
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def transform(self, visible: torch.Tensor) -> torch.Tensor:
        """
        Convert visible input data into hidden-layer feature probabilities.

        These features become the input to the next RBM during pre-training.
        """
        hidden_probabilities, _ = self.sample_hidden(visible)
        return hidden_probabilities


# -----------------------------------------------------------------------------
# 4. RBM TRAINING FUNCTION
# -----------------------------------------------------------------------------

def train_rbm(
    rbm: RBM,
    data: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    cd_k: int,
    layer_name: str
) -> None:
    """Train one RBM using mini-batch Contrastive Divergence."""

    # Wrap feature data in a TensorDataset and create shuffled mini-batches.
    loader = DataLoader(
        TensorDataset(data),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )

    rbm.train()  # Set RBM to training mode.

    for epoch in range(epochs):
        total_reconstruction_error = 0.0
        total_samples = 0

        for (batch,) in loader:
            batch = batch.to(device)  # Move mini-batch to CPU or GPU.

            # Manually update RBM weights and biases using CD-k.
            rbm.contrastive_divergence(batch, learning_rate, cd_k)

            # Reconstruction error is monitored; it is not the CD update rule.
            with torch.no_grad():
                hidden_probabilities = rbm.transform(batch)
                reconstruction, _ = rbm.sample_visible(hidden_probabilities)

                batch_error = F.mse_loss(
                    reconstruction, batch, reduction="sum"
                )

            total_reconstruction_error += batch_error.item()
            total_samples += batch.size(0)

        # Average reconstruction error per sample for this epoch.
        mean_error = total_reconstruction_error / total_samples

        print(
            f"{layer_name} | Epoch {epoch + 1:02d}/{epochs:02d} "
            f"| Reconstruction MSE: {mean_error:.6f}"
        )


# -----------------------------------------------------------------------------
# 5. DEEP BELIEF NETWORK (DBN)
# -----------------------------------------------------------------------------

class DBN(nn.Module):
    """
    Stack pretrained RBM encoders and add a supervised classification head.

    Encoder: 784 -> 512 -> 256 -> 128
    Classifier: 128 -> 10
    """

    def __init__(self, rbm1: RBM, rbm2: RBM, rbm3: RBM):
        super().__init__()

        # Fully connected layers corresponding to the pretrained RBMs.
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)

        # Ten output classes represent digits 0 through 9.
        self.classifier = nn.Linear(128, 10)

        # Initialize encoder parameters from the pretrained RBMs.
        with torch.no_grad():
            # RBM W is (visible, hidden); nn.Linear weight is (hidden, visible).
            self.fc1.weight.copy_(rbm1.W.T)
            self.fc1.bias.copy_(rbm1.h_bias)

            self.fc2.weight.copy_(rbm2.W.T)
            self.fc2.bias.copy_(rbm2.h_bias)

            self.fc3.weight.copy_(rbm3.W.T)
            self.fc3.bias.copy_(rbm3.h_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass an image batch through the DBN and return class logits."""

        # Flatten each 28x28 image into a vector of 784 pixel values.
        x = x.view(x.size(0), -1)

        # Compute learned representations at each hidden layer.
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))

        # Return raw logits. CrossEntropyLoss applies log-softmax internally.
        return self.classifier(x)


# -----------------------------------------------------------------------------
# 6. MODEL EVALUATION
# -----------------------------------------------------------------------------

def evaluate(model, loader, device):
    """Evaluate classification loss and accuracy on a data loader."""

    model.eval()  # Disable training-specific behavior such as dropout.

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    # No gradients are needed during evaluation.
    with torch.no_grad():
        for images, labels in loader:
            # Move images to device and flatten them.
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)

            # Forward pass and classification loss.
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)

            # Predicted class is the index with the highest logit.
            predictions = logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


# -----------------------------------------------------------------------------
# 7. MAIN FUNCTION: COMPLETE DBN PIPELINE
# -----------------------------------------------------------------------------

def main():

    # -------------------------------------------------------------------------
    # 7.1 COMMAND-LINE ARGUMENTS
    # -------------------------------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Train a fully commented PyTorch DBN on MNIST."
    )

    # Dataset and output folders.
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./outputs")

    # Number of unsupervised pre-training epochs for each RBM.
    parser.add_argument("--pretrain-epochs", type=int, default=5)

    # Number of supervised fine-tuning epochs for the complete DBN.
    parser.add_argument("--finetune-epochs", type=int, default=5)

    # Number of examples in each mini-batch.
    parser.add_argument("--batch-size", type=int, default=128)

    # Learning rate for Adam during supervised fine-tuning.
    parser.add_argument("--learning-rate", type=float, default=0.001)

    # Learning rate for manual RBM CD-k updates.
    parser.add_argument("--rbm-learning-rate", type=float, default=0.01)

    # Number of Gibbs sampling steps used by Contrastive Divergence.
    parser.add_argument("--cd-k", type=int, default=1)

    # Random seed for reproducibility.
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Validate user-provided training settings.
    if args.pretrain_epochs < 1 or args.finetune_epochs < 1:
        parser.error("Epoch counts must be at least 1.")
    if args.batch_size < 1 or args.cd_k < 1:
        parser.error("Batch size and --cd-k must be at least 1.")

    # Set seeds before initializing the model.
    set_seed(args.seed)

    # Use CUDA when available; otherwise use CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -------------------------------------------------------------------------
    # 7.2 LOAD MNIST DATASET
    # -------------------------------------------------------------------------

    # Convert images to tensors with pixel values in [0, 1].
    transform = transforms.ToTensor()

    # Load the 60,000-image MNIST training split.
    train_dataset = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transform
    )

    # Load the 10,000-image MNIST test split.
    test_dataset = datasets.MNIST(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transform
    )

    # Create mini-batches for supervised fine-tuning.
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )

    # Test data is not shuffled.
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    # Raw MNIST images have shape (N, 28, 28).
    # Flatten to (N, 784) and normalize pixel values to [0, 1].
    train_pixels = train_dataset.data.float().view(-1, 784) / 255.0

    print(f"Training samples: {len(train_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")

    # -------------------------------------------------------------------------
    # 7.3 UNSUPERVISED PRE-TRAINING: RBM 1 (784 -> 512)
    # -------------------------------------------------------------------------

    print("\n[1/3] Unsupervised layer-wise RBM pretraining")

    # First RBM learns 512 features from the 784 input pixels.
    rbm1 = RBM(n_visible=784, n_hidden=512).to(device)

    train_rbm(
        rbm=rbm1,
        data=train_pixels,
        device=device,
        epochs=args.pretrain_epochs,
        batch_size=args.batch_size,
        learning_rate=args.rbm_learning_rate,
        cd_k=args.cd_k,
        layer_name="RBM 1 (784 -> 512)"
    )

    # Transform original pixels into first-level hidden features.
    with torch.no_grad():
        h1 = rbm1.transform(train_pixels.to(device)).cpu()

    # -------------------------------------------------------------------------
    # 7.4 UNSUPERVISED PRE-TRAINING: RBM 2 (512 -> 256)
    # -------------------------------------------------------------------------

    # Second RBM learns from the features generated by RBM 1.
    rbm2 = RBM(n_visible=512, n_hidden=256).to(device)

    train_rbm(
        rbm=rbm2,
        data=h1,
        device=device,
        epochs=args.pretrain_epochs,
        batch_size=args.batch_size,
        learning_rate=args.rbm_learning_rate,
        cd_k=args.cd_k,
        layer_name="RBM 2 (512 -> 256)"
    )

    # Transform first-level features into second-level features.
    with torch.no_grad():
        h2 = rbm2.transform(h1.to(device)).cpu()

    # -------------------------------------------------------------------------
    # 7.5 UNSUPERVISED PRE-TRAINING: RBM 3 (256 -> 128)
    # -------------------------------------------------------------------------

    # Third RBM learns a more compact representation.
    rbm3 = RBM(n_visible=256, n_hidden=128).to(device)

    train_rbm(
        rbm=rbm3,
        data=h2,
        device=device,
        epochs=args.pretrain_epochs,
        batch_size=args.batch_size,
        learning_rate=args.rbm_learning_rate,
        cd_k=args.cd_k,
        layer_name="RBM 3 (256 -> 128)"
    )

    # -------------------------------------------------------------------------
    # 7.6 BUILD DBN FROM PRETRAINED RBMS
    # -------------------------------------------------------------------------

    print("\n[2/3] Build DBN and supervised fine-tuning")

    # Initialize DBN encoder weights using all three pretrained RBMs.
    model = DBN(rbm1=rbm1, rbm2=rbm2, rbm3=rbm3).to(device)

    # Adam updates all DBN parameters during supervised fine-tuning.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    # Cross-entropy is suitable for ten-class classification.
    criterion = nn.CrossEntropyLoss()

    # -------------------------------------------------------------------------
    # 7.7 SUPERVISED FINE-TUNING WITH BACKPROPAGATION
    # -------------------------------------------------------------------------

    for epoch in range(args.finetune_epochs):
        model.train()  # Enable training mode.

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            # Flatten images and move images/labels to the selected device.
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)

            # Clear gradients left from the previous mini-batch.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass: calculate class logits.
            logits = model(images)

            # Compare predictions with the ground-truth labels.
            loss = criterion(logits, labels)

            # Backward pass: calculate gradients for all trainable parameters.
            loss.backward()

            # Update weights and biases using Adam.
            optimizer.step()

            # Accumulate loss and classification statistics.
            running_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        # Calculate epoch-level mean loss and training accuracy.
        average_loss = running_loss / total
        train_accuracy = 100.0 * correct / total

        print(
            f"Fine-tune | Epoch {epoch + 1:02d}/"
            f"{args.finetune_epochs:02d} "
            f"| Loss: {average_loss:.4f} "
            f"| Train accuracy: {train_accuracy:.2f}%"
        )

    # -------------------------------------------------------------------------
    # 7.8 FINAL TEST EVALUATION
    # -------------------------------------------------------------------------

    print("\n[3/3] Test evaluation")

    # Evaluate on the separate MNIST test split.
    test_loss, test_accuracy = evaluate(model, test_loader, device)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")

    # -------------------------------------------------------------------------
    # 7.9 SAVE MODEL CHECKPOINT
    # -------------------------------------------------------------------------

    # Create output folder if it does not already exist.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the trained DBN parameters and experiment metadata.
    checkpoint_path = output_dir / "dbn_mnist.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "test_accuracy": test_accuracy,
            "architecture": [784, 512, 256, 128, 10],
            "seed": args.seed
        },
        checkpoint_path
    )

    print(f"Saved model checkpoint to: {checkpoint_path}")


# -----------------------------------------------------------------------------
# 8. PYTHON ENTRY POINT
# -----------------------------------------------------------------------------

# Run main() only when this file is executed directly.
# Importing this file from another Python script will not start training.
if __name__ == "__main__":
    main()
