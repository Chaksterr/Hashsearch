"""Data: CIFAR-10 (60,000 small images, 10 classes).

The images are split as in deep hashing papers:
  - query:    1,000 images (100 per class), the images we search with
  - database: the other 59,000 images, the images we search in
  - training: 5,000 images (500 per class), taken from the database
"""

import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ["airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ResNet was trained on 224x224 ImageNet images: resize and normalize the same way.
TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def load_cifar10(transform=TRANSFORM, root="data"):
    """All 60,000 images and their labels (downloaded the first time)."""
    train = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root, train=False, download=True, transform=transform)
    labels = np.array(train.targets + test.targets)
    return ConcatDataset([train, test]), labels


def split(labels, seed=0):
    """Returns the image ids of the training, query and database sets."""
    rng = np.random.default_rng(seed)
    query, train = [], []
    for c in range(len(CLASSES)):
        ids = rng.permutation(np.flatnonzero(labels == c))
        query.extend(ids[:100])
        train.extend(ids[100:600])
    query = np.sort(query)
    database = np.setdiff1d(np.arange(len(labels)), query)
    return np.sort(train), query, database


def make_loader(images, ids, shuffle=False, batch_size=64):
    return DataLoader(Subset(images, ids), batch_size=batch_size, shuffle=shuffle, num_workers=4)
