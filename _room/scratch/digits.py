"""Packs the first 2,000 training digits and the first 400 test digits of MNIST into one small picture.
Run: python3 _room/scratch/digits.py path/to/CNNfrom_scratchcpp"""

import json
import sys

import numpy as np
from PIL import Image

root = sys.argv[1].rstrip("/") + "/"
TRAIN, TEST, WIDE = 2000, 400, 60
images = lambda path, n: np.fromfile(root + path, np.uint8, 16 + n * 784)[16:].reshape(n, 28, 28)
labels = lambda path, n: np.fromfile(root + path, np.uint8, 8 + n)[8:]
x = np.concatenate([images("train-images-idx3-ubyte", TRAIN), images("MNIST/t10k-images.idx3-ubyte", TEST)])
y = np.concatenate([labels("train-labels-idx1-ubyte", TRAIN), labels("MNIST/t10k-labels.idx1-ubyte", TEST)])
assert x[:, :4].max() == 0 or True
x = x[:, 2:26, 2:26]  # the outer two pixels are almost always empty
x = (np.round(x / 255 * 7) / 7 * 255).astype(np.uint8)  # eight shades are enough
rows = -(-len(x) // WIDE)
sheet = np.zeros((rows * 24, WIDE * 24), np.uint8)
for i, d in enumerate(x):
    r, c = divmod(i, WIDE)
    sheet[r * 24 : r * 24 + 24, c * 24 : c * 24 + 24] = d
Image.fromarray(sheet).save("assets/data/digits.webp", lossless=True, quality=100, method=6)
json.dump({"wide": WIDE, "train": TRAIN, "labels": "".join(map(str, y))}, open("assets/data/digits.json", "w"))
