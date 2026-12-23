"""Utilitaires reproductibles pour les expériences."""
import gzip
import struct
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "donnees"
MODELS = ROOT / "modeles"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(2)
plt.rcParams.update({"figure.dpi": 105, "axes.spines.top": False, "axes.spines.right": False})


def seed(n=42):
    np.random.seed(n)
    torch.manual_seed(n)


def mnist(fashion=False):
    if not fashion:
        from gan_mnist import load_mnist
        a, b = load_mnist()
        return tuple(((x+1)/2, y) for x, y in (a.tensors, b.tensors))
    base = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    partitions = []
    for split in ("train", "t10k"):
        arrays = []
        for kind, header in (("images-idx3", 16), ("labels-idx1", 8)):
            name = f"{split}-{kind}-ubyte.gz"
            path = DATA / name
            if not path.exists():
                urlretrieve(base + name, path)
            with gzip.open(path, "rb") as f:
                raw = np.frombuffer(f.read()[header:], dtype=np.uint8).copy()
            arrays.append(torch.from_numpy(raw))
        x, y = arrays
        partitions.append((x.reshape(-1, 1, 28, 28).float()/255, y.long()))
    return tuple(partitions)


def batches(x, y=None, batch=64, steps=200):
    for _ in range(steps):
        idx = torch.randint(len(x), (batch,))
        yield x[idx].to(DEVICE), None if y is None else y[idx].to(DEVICE)


def grid(images, title="", cols=8, labels=None, vmin=0, vmax=1):
    images = images.detach().cpu().reshape(-1, *images.shape[-2:])
    rows = int(np.ceil(len(images)/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*1.05, rows*1.15+0.4), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(images):
            ax.imshow(images[i], cmap="gray", vmin=vmin, vmax=vmax)
            if labels is not None and i < len(labels):
                ax.set_title(str(labels[i]), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def curve(history, title="Apprentissage", labels=None):
    h = np.asarray(history)
    plt.figure(figsize=(6, 2.6))
    if h.ndim == 1:
        plt.plot(h)
    else:
        for i in range(h.shape[1]):
            plt.plot(h[:, i], label=labels[i] if labels else str(i))
        plt.legend()
    plt.xlabel("Itération")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def train(model, x, y, loss_fn, steps=300, batch=64, lr=.001):
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    for a, b in batches(x, y, batch, steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, a, b)
        loss.backward()
        opt.step()
        history.append(loss.item())
    model.eval()
    return history


def save(model, name):
    torch.save(model.state_dict(), MODELS / (name+".pt"))


def load(model, name):
    model.load_state_dict(torch.load(MODELS/(name+".pt"), map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def onehot(y):
    return F.one_hot(y, 10).float()
