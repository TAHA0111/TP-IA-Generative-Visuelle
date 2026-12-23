"""Données, architectures et préentraînement pour les expériences MNIST."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
LATENT_DIM = 100
N_CLASSES = 10
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "modeles"


def load_mnist():
    """Charge les partitions MNIST officielles et ramène les pixels à [−1, 1]."""
    path = ROOT / "donnees" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".npz.part")
        urlretrieve(MNIST_URL, partial)
        partial.replace(path)
    with np.load(path, allow_pickle=False) as data:
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]

    def dataset(images, labels):
        images = torch.from_numpy(images).float().unsqueeze(1).div_(127.5).sub_(1)
        return TensorDataset(images, torch.from_numpy(labels).long())

    return dataset(x_train, y_train), dataset(x_test, y_test)


def one_hot(labels):
    return F.one_hot(labels, N_CLASSES).float()


class DenseGenerator(nn.Module):
    """Q7. Générateur conditionnel entièrement connecté."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(LATENT_DIM + N_CLASSES, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Tanh(),
            nn.Unflatten(1, (1, 28, 28)),
        )

    def forward(self, z, y):
        return self.layers(torch.cat((z.flatten(1), y), dim=1))


class DenseDiscriminator(nn.Module):
    """Q7. Logit de compatibilité entre une image et sa classe."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(784 + N_CLASSES, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, y):
        return self.layers(torch.cat((x.flatten(1), y), dim=1))


class ConvGenerator(nn.Module):
    """Q8 et TP2. Passage de 7 × 7 à 14 × 14 puis à 28 × 28."""

    def __init__(self, conditioned=False):
        super().__init__()
        self.conditioned = conditioned
        self.layers = nn.Sequential(
            nn.Linear(LATENT_DIM + N_CLASSES * conditioned, 64 * 7 * 7, bias=False),
            nn.Unflatten(1, (64, 7, 7)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z, y=None):
        z = z.flatten(1)
        if self.conditioned:
            z = torch.cat((z, y), dim=1)
        return self.layers(z)


class ConvDiscriminator(nn.Module):
    """Q8 et TP2. Deux convolutions stridées et un logit de sortie."""

    def __init__(self, conditioned=False):
        super().__init__()
        self.conditioned = conditioned
        self.layers = nn.Sequential(
            nn.Conv2d(1 + N_CLASSES * conditioned, 24, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(24, 48, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(48 * 7 * 7, 1),
        )

    def forward(self, x, y=None):
        if self.conditioned:
            planes = y[:, :, None, None].expand(-1, -1, *x.shape[-2:])
            x = torch.cat((x, planes), dim=1)
        return self.layers(x)


class LeNet5(nn.Module):
    """LeNet-5 pour MNIST avec padding initial et dix logits de sortie."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2),
            nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5),
            nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, N_CLASSES),
        )

    def forward(self, x):
        return self.layers(x)


def mnist_models(name):
    if name == "gan_dense":
        return DenseGenerator(), DenseDiscriminator()
    if name == "gan_conv":
        return ConvGenerator(conditioned=True), ConvDiscriminator(conditioned=True)
    if name == "dcgan":
        return ConvGenerator(), ConvDiscriminator()
    raise ValueError(f"Architecture inconnue {name!r}")


def train_gan(name, train_set, epochs):
    torch.manual_seed(SEED)
    G, D = (net.to(DEVICE) for net in mnist_models(name))
    opt_g = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    conditional = name != "dcgan"
    loader = DataLoader(train_set, batch_size=128, shuffle=True)
    history = []

    for epoch in range(epochs):
        losses = torch.zeros(2, device=DEVICE)
        for x, labels in loader:
            x = x.to(DEVICE)
            y = one_hot(labels.to(DEVICE)) if conditional else None
            z = torch.randn(len(x), LATENT_DIM, device=DEVICE)
            fake = G(z, y)

            opt_d.zero_grad(set_to_none=True)
            real_logits = D(x, y)
            fake_logits = D(fake.detach(), y)
            loss_d = bce(real_logits, torch.ones_like(real_logits))
            loss_d = loss_d + bce(fake_logits, torch.zeros_like(fake_logits))
            loss_d.backward()
            opt_d.step()

            D.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            fooled_logits = D(fake, y)
            loss_g = bce(fooled_logits, torch.ones_like(fooled_logits))
            loss_g.backward()
            opt_g.step()
            D.requires_grad_(True)
            losses += torch.stack((loss_d.detach(), loss_g.detach()))

        mean_losses = (losses / len(loader)).tolist()
        history.append(mean_losses)
        print(f"{name} {epoch + 1:02d}/{epochs}  D={mean_losses[0]:.3f}  G={mean_losses[1]:.3f}",
              flush=True)

    return G.eval(), history


def train_lenet(train_set, epochs):
    torch.manual_seed(SEED)
    model = LeNet5().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(train_set, batch_size=128, shuffle=True)
    for epoch in range(epochs):
        n_correct = 0
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            F.cross_entropy(logits, labels).backward()
            optimizer.step()
            n_correct += int((logits.detach().argmax(1) == labels).sum())
        print(f"lenet5 {epoch + 1:02d}/{epochs}  exactitude train={n_correct / len(train_set):.2%}",
              flush=True)
    return model.eval()


def get_model(name, train_set, epochs, *, force=False):
    """Charge les poids locaux ou préentraîne le modèle s'ils sont absents."""
    path = CHECKPOINTS / f"{name}.pt"
    if path.exists() and not force:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = LeNet5() if name == "lenet5" else mnist_models(name)[0]
        model.load_state_dict(state["weights"])
        return model.to(DEVICE).eval(), state["epochs"], state["history"]

    if name == "lenet5":
        model, history = train_lenet(train_set, epochs), []
    else:
        model, history = train_gan(name, train_set, epochs)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"weights": model.state_dict(), "epochs": epochs, "history": history}, temporary)
    temporary.replace(path)
    return model, epochs, history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modele", choices=("gan_dense", "gan_conv", "dcgan", "lenet5"))
    parser.add_argument("epoques", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.epoques < 1:
        parser.error("Le nombre d'époques doit être positif.")
    torch.set_num_threads(4)
    train, _ = load_mnist()
    get_model(args.modele, train, args.epoques, force=args.force)
