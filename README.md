# hashsearch

Search similar images fast by turning each image into a **short binary code**.

```
image ──► CNN (ResNet-18) ──► hash layer ──► 1 0 1 1 0 0 1 0 ...  (64 bits = 8 bytes)
```

Two images are similar when their codes have **few different bits** (Hamming distance).

## The idea in 3 steps

1. **A CNN understands the image**: a pretrained ResNet-18 gives 512 features.
2. **A hash layer turns the features into bits**. It uses `tanh` during training, because the network needs a smooth function to learn, and `sign` at search time to get real 0/1 bits.
3. **Search by Hamming distance**: XOR the two codes and count the 1s. This is very fast and uses very little memory.

The network learns with three losses:

| Loss | Goal |
|---|---|
| Similarity | Same class → close codes, different class → distant codes |
| Quantization | Values close to -1 or +1 |
| Balance | Each bit is 1 for about half of the images |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python train.py                                            # train (64 bits, 10 epochs)
python evaluate.py --checkpoint checkpoints/model_64bits.pt  # measure + example picture
```

CIFAR-10 (about 170 MB) and the ResNet-18 weights are downloaded automatically the first time. A GPU is used if one is available.

## Results

CIFAR-10, 64 bits, 10 epochs: 1,000 query images searched in a database of 59,000.

| Method | mAP | Memory |
|---|---|---|
| Deep hashing | **0.877** | 0.47 MB (64 bits per image) |
| LSH | 0.837 | 0.47 MB (64 bits per image) |
| Float vectors | n/a | 120.83 MB (512 floats per image) |

- **mAP** (mean average precision) measures how well images of the same class are ranked first. 1.0 is perfect.
- **LSH** keeps the sign of random projections and learns no bits. Here it uses the features of the trained CNN, so it already benefits from training. On features from the original ResNet-18, its score would be lower.
- The codes take **256 times less memory** than the float vectors.

Example search (green = same class as the query, red = wrong):

![Example search](results/example_search.png)

## Files

| File | Role |
|---|---|
| `data.py` | CIFAR-10: 5,000 training, 1,000 query, 59,000 database images |
| `model.py` | CNN + hash layer |
| `train.py` | Loss and training |
| `evaluate.py` | Hamming search, mAP, LSH comparison, example picture |

## Reference

Li, Wang, Kang. *Feature Learning based Deep Supervised Hashing with Pairwise Labels* (DPSH), IJCAI 2016.
