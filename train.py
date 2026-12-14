"""Train the model.

    python train.py              # 64 bits, 10 epochs
    python train.py --bits 32
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from data import load_cifar10, make_loader, split
from model import DeepHash


def hashing_loss(u, labels):
    """DPSH loss (Li et al. 2016) = similarity + 0.1 * quantization + 0.01 * balance.

    u:      relaxed codes of the batch, values in ]-1, 1[
    labels: class of each image
    """
    same_class = (labels[:, None] == labels[None, :]).float()

    # 1. Similarity: same class -> large inner product (close codes),
    #    different class -> small inner product (distant codes).
    theta = 0.5 * u @ u.T
    similarity = (F.softplus(theta) - same_class * theta).mean()  # softplus(t) = log(1 + e^t)

    # 2. Quantization: push every value towards -1 or +1, so that sign() loses little.
    quantization = (u.abs() - 1).pow(2).mean()

    # 3. Balance: each bit should be 1 for about half of the images.
    balance = u.mean(dim=0).pow(2).mean()

    return similarity + 0.1 * quantization + 0.01 * balance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, labels = load_cifar10()
    train_ids, _, _ = split(labels)
    loader = make_loader(images, train_ids, shuffle=True)

    model = DeepHash(args.bits).to(device)
    optimizer = torch.optim.Adam([
        {"params": model.cnn.parameters(), "lr": 1e-4},         # small steps: already pretrained
        {"params": model.hash_layer.parameters(), "lr": 1e-3},  # new layer: learns faster
    ])

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = hashing_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch}/{args.epochs}   loss = {total / len(loader):.4f}")

    Path("checkpoints").mkdir(exist_ok=True)
    path = f"checkpoints/model_{args.bits}bits.pt"
    torch.save({"bits": args.bits, "weights": model.state_dict()}, path)
    print(f"saved {path}   next: python evaluate.py --checkpoint {path}")


if __name__ == "__main__":
    main()
