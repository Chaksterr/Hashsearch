"""Index the database, search with every query, and measure the results.

    python evaluate.py --checkpoint checkpoints/model_64bits.pt

Prints mAP and memory for:
  - Deep hashing: the trained model
  - LSH:          random projections of the same CNN features, nothing learned
and saves an example search to results/example_search.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data import CLASSES, load_cifar10, make_loader, split
from model import DeepHash


def encode_all(model, loader, device):
    """Bits (n x K, 0/1) and CNN features of every image in the loader."""
    model.eval()
    bits, features = [], []
    for x, _ in loader:
        b, f = model.encode(x.to(device))
        bits.append(b.cpu())
        features.append(f.cpu())
    return torch.cat(bits).numpy(), torch.cat(features).numpy()


def hamming(query_code, database_codes):
    """Number of different bits: XOR, then count the 1s (codes packed in bytes)."""
    xor = np.bitwise_xor(database_codes, query_code)
    return np.unpackbits(xor, axis=1).sum(axis=1)


def mean_average_precision(query_bits, db_bits, query_labels, db_labels):
    """For each query: rank the database by Hamming distance, then average the precision
    measured at every correct result (same class). mAP = mean over all queries."""
    q_codes, db_codes = np.packbits(query_bits, axis=1), np.packbits(db_bits, axis=1)
    aps = []
    for code, label in zip(q_codes, query_labels):
        ranking = np.argsort(hamming(code, db_codes), kind="stable")
        correct = db_labels[ranking] == label
        precision_at_each_hit = np.cumsum(correct)[correct] / (np.flatnonzero(correct) + 1)
        aps.append(precision_at_each_hit.mean())
    return float(np.mean(aps))


def lsh(features, bits, seed=0):
    """Baseline: project on random hyperplanes and keep the sign."""
    planes = np.random.default_rng(seed).standard_normal((features.shape[1], bits))
    return ((features - features.mean(axis=0)) @ planes > 0).astype(np.uint8)


def save_example(query_id, query_bits, db_bits, db_ids, labels, k=10):
    """Picture of one query and its top-k results (green = same class, red = wrong)."""
    raw_images, _ = load_cifar10(transform=None)
    distances = hamming(np.packbits(query_bits), np.packbits(db_bits, axis=1))
    top = np.argsort(distances, kind="stable")[:k]

    fig, axes = plt.subplots(1, k + 1, figsize=(2 * (k + 1), 2.6))
    axes[0].imshow(raw_images[query_id][0])
    axes[0].set_title(f"QUERY\n{CLASSES[labels[query_id]]}", fontweight="bold")
    for ax, i in zip(axes[1:], top):
        image_id = db_ids[i]
        ax.imshow(raw_images[image_id][0])
        ax.set_title(f"{CLASSES[labels[image_id]]}\ndistance {distances[i]}", fontsize=9)
        color = "green" if labels[image_id] == labels[query_id] else "red"
        for side in ax.spines.values():
            side.set_edgecolor(color)
            side.set_linewidth(4)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/example_search.png", dpi=120)
    print("saved results/example_search.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--query", type=int, default=0, help="which query to show (0-999)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device)
    bits = checkpoint["bits"]
    model = DeepHash(bits).to(device)
    model.load_state_dict(checkpoint["weights"])

    images, labels = load_cifar10()
    _, query_ids, db_ids = split(labels)
    print("encoding the query and database images...")
    q_bits, q_feat = encode_all(model, make_loader(images, query_ids), device)
    db_bits, db_feat = encode_all(model, make_loader(images, db_ids), device)

    deep_map = mean_average_precision(q_bits, db_bits, labels[query_ids], labels[db_ids])
    lsh_bits = lsh(np.vstack([q_feat, db_feat]), bits)
    lsh_map = mean_average_precision(lsh_bits[:len(q_bits)], lsh_bits[len(q_bits):],
                                     labels[query_ids], labels[db_ids])

    n = len(db_ids)
    print(f"\nDatabase: {n} images   Queries: {len(query_ids)}\n")
    print(f"{'Method':<14}{'mAP':>8}{'Memory':>14}")
    print(f"{'Deep hashing':<14}{deep_map:>8.3f}{n * bits / 8 / 1e6:>11.2f} MB   ({bits} bits per image)")
    print(f"{'LSH':<14}{lsh_map:>8.3f}{n * bits / 8 / 1e6:>11.2f} MB   ({bits} bits per image)")
    print(f"{'Float vectors':<14}{'':>8}{n * 512 * 4 / 1e6:>11.2f} MB   (512 floats per image)\n")

    i = args.query
    save_example(query_ids[i], q_bits[i], db_bits, db_ids, labels)


if __name__ == "__main__":
    main()
