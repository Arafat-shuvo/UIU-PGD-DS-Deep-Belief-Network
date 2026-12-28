# Deep Belief Network (DBN) with PyTorch — MNIST Classification

A PyTorch implementation of a **Deep Belief Network (DBN)** built by stacking three Bernoulli Restricted Boltzmann Machines (RBMs). The project demonstrates unsupervised layer-wise pretraining with Contrastive Divergence (CD-k), followed by supervised fine-tuning for handwritten digit classification on the MNIST dataset.

This repository is part of the **UIU PGD in Data Science** learning projects.

## Project Overview

A Deep Belief Network is a generative, probabilistic deep learning model formed by stacking Restricted Boltzmann Machines. This implementation uses RBM pretraining to initialize a feed-forward neural network before supervised classification.

### Model Architecture

| Component | Architecture |
|---|---|
| Input | 784 flattened MNIST pixels |
| RBM 1 | 784 → 512 hidden units |
| RBM 2 | 512 → 256 hidden units |
| RBM 3 | 256 → 128 hidden units |
| Classifier | 128 → 10 digit classes |
| Dataset | MNIST handwritten digits |

## Key Features

- Bernoulli Restricted Boltzmann Machine (RBM) implemented with PyTorch
- Contrastive Divergence (CD-k) training
- Layer-wise unsupervised pretraining
- Stacked Deep Belief Network architecture
- Supervised fine-tuning with Adam optimizer
- MNIST training and test evaluation
- CPU and CUDA device selection
- Reproducible experiments with configurable random seed
- Model checkpoint export in PyTorch `.pth` format
- Fully commented educational implementation

## Repository Contents

| File | Description |
|---|---|
| [`dbn_mnist.py`](dbn_mnist.py) | Main Deep Belief Network implementation |
| [`dbn_mnist_commented.py`](dbn_mnist_commented.py) | Commented implementation for step-by-step learning |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Arafat-shuvo/UIU-PGD-DS-Deep-Belief-Network.git
cd UIU-PGD-DS-Deep-Belief-Network
```

### 2. Install dependencies

```bash
pip install torch torchvision matplotlib tqdm
```

### 3. Train and evaluate the model

```bash
python dbn_mnist.py
```

The MNIST dataset is downloaded automatically if it is not already available. The trained checkpoint is saved to `outputs/dbn_mnist.pth`.

### Optional training arguments

```bash
python dbn_mnist.py --pretrain-epochs 5 --finetune-epochs 5 --batch-size 128 --cd-k 1 --seed 42
```

Use `python dbn_mnist.py --help` to see all available options.

## Methodology

1. **Data preparation:** Load MNIST images and normalize pixel values to the range [0, 1].
2. **Unsupervised pretraining:** Train three RBMs sequentially using Contrastive Divergence.
3. **Weight initialization:** Transfer pretrained RBM weights and hidden biases to the corresponding neural network layers.
4. **Supervised fine-tuning:** Train the classifier using cross-entropy loss and the Adam optimizer.
5. **Evaluation:** Report test loss and classification accuracy.
6. **Checkpointing:** Save the model state, architecture, seed, and test accuracy.

## Technologies

- Python
- PyTorch
- Torchvision
- Deep Learning
- Restricted Boltzmann Machine (RBM)
- Deep Belief Network (DBN)
- Contrastive Divergence
- MNIST
- CUDA (when available)

## Learning Outcomes

This project is intended to help learners understand:

- The fundamentals of Restricted Boltzmann Machines
- Energy-based probabilistic models
- Contrastive Divergence learning
- Greedy layer-wise pretraining
- Deep Belief Network architecture
- Transfer of pretrained RBM parameters
- Supervised neural network fine-tuning
- Model evaluation and reproducibility in PyTorch

## Author

**Md. Arafat Hossain**  
AI and Data Science Researcher  
GitHub: [@Arafat-shuvo](https://github.com/Arafat-shuvo)

## Citation and Reuse

If you use this repository in academic work, please cite or link to the repository and describe the version you used. No specific license is currently declared; contact the author before redistributing or reusing the code beyond applicable platform permissions.

---

**Topics:** Deep Belief Network, Restricted Boltzmann Machine, PyTorch, MNIST Classification, Contrastive Divergence, Deep Learning, Neural Networks, Data Science.

---

## 💖 Support My Work

If you find this project helpful, consider supporting my work on Patreon.

[![Support me on Patreon](https://img.shields.io/badge/Support%20me%20on-Patreon-FF424D?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/ArafatShuvo)
