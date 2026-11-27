"""Run FedJQCD on MNIST, CIFAR-10, or prepared Shakespeare client shards."""
# Adapted from the upstream FedJQCD runner and Shakespeare support code.

import argparse
import csv
import math
import random
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

from fedjqcd_core import Client, Server


class ImageCNN(nn.Sequential):
    def __init__(self, dataset):
        if dataset == "MNIST":
            layers = [
                nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(), nn.Linear(32 * 13 * 13, 10),
            ]
        else:
            layers = [
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10),
            ]
        super().__init__(*layers)


class ShakespeareLSTM(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.dropout = nn.Dropout(0.2)
        self.embedding = nn.Embedding(80, hidden_dim, padding_idx=0)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, dropout=0.2, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 80)

    def forward(self, tokens):
        # The prepared shards contain fixed-length sequences.
        embedded = self.embedding(tokens)
        lengths = [tokens.shape[1]] * len(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        return self.classifier(self.dropout(output[:, -1, :].relu())).log_softmax(dim=1)


def split_images(dataset, num_clients, alpha):
    if alpha is None:
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        size = len(indices) // num_clients
        return [Subset(dataset, indices[i * size:(i + 1) * size]) for i in range(num_clients)]

    partitions = [[] for _ in range(num_clients)]
    labels = np.asarray(dataset.targets)
    for label in range(10):
        indices = np.flatnonzero(labels == label)
        proportions = np.random.dirichlet(np.full(num_clients, alpha))
        counts = (proportions * len(indices)).astype(int)
        counts[-1] = len(indices) - counts[:-1].sum()
        np.random.shuffle(indices)
        for partition, chunk in zip(partitions, np.split(indices, counts.cumsum()[:-1])):
            partition.extend(chunk.tolist())
    return [Subset(dataset, indices) for indices in partitions]


def load_shard(path):
    if not path.is_file():
        raise SystemExit(f"Missing Shakespeare shard: {path}")
    # The upstream shard format embeds a pickled dictionary.
    with np.load(path, allow_pickle=True) as archive:
        data = archive["data"].item()
    return TensorDataset(torch.as_tensor(data["x"], dtype=torch.long),
                         torch.as_tensor(data["y"], dtype=torch.long))


def load_experiment(args):
    if args.dataset == "Shakespeare":
        root = args.shakespeare_dir
        if root is None:
            raise SystemExit("Shakespeare requires --shakespeare-dir with trusted train/test shards.")
        train = [load_shard(root / "train" / f"{i}.npz") for i in range(args.num_clients)]
        test = [load_shard(root / "test" / f"{i}.npz") for i in range(args.num_clients)]
        return ShakespeareLSTM(args.feature_dim), train, ConcatDataset(test)

    from torchvision import datasets, transforms

    if args.dataset == "MNIST":
        dataset_type = datasets.MNIST
        train_transform = test_transform = transforms.ToTensor()
    else:
        dataset_type = datasets.CIFAR10
        normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train = dataset_type(args.data_dir, train=True, download=True, transform=train_transform)
    test = dataset_type(args.data_dir, train=False, download=True, transform=test_transform)
    alpha = args.noniid_alpha if args.noniid else None
    return ImageCNN(args.dataset), split_images(train, args.num_clients, alpha), test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    loss = 0.0
    for inputs, labels in loader:
        labels = labels.to(device)
        scores = model(inputs.to(device))
        correct += (scores.argmax(dim=1) == labels).sum().item()
        loss += nn.functional.cross_entropy(scores, labels, reduction="sum").item()
    total = len(loader.dataset)
    return correct / total, loss / total


def run(args, seed, writer, output, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model, train, test = load_experiment(args)
    train = [partition for partition in train if len(partition)]
    if not train or not len(test):
        raise ValueError("Training and evaluation each require at least one sample.")
    model.to(device)
    clients = [
        Client(model, DataLoader(partition, batch_size=args.batch_size, shuffle=True))
        for partition in train
    ]
    server = Server(model, len(clients))
    test_loader = DataLoader(test, batch_size=128)
    selected_count = max(1, int(args.c * len(clients)))
    parameter_count = server.weights.numel()
    model_groups = math.ceil(parameter_count / args.group_size)
    control_groups = math.ceil(parameter_count / args.quant_control_group_size)
    # Each simulated channel has packed codes and two FP32 metadata values per group.
    model_upload_bits = parameter_count * args.quant_bits + model_groups * 64
    control_upload_bits = parameter_count * args.quant_control_bits + control_groups * 64
    upload_bits = model_upload_bits + control_upload_bits

    for round_number in range(1, args.rounds + 1):
        weights = server.weights
        selected_clients = random.sample(clients, selected_count)
        updates = [
            client.train(weights, server.control, epochs=args.local_epochs, lr=args.eta_local,
                         bits=args.quant_bits, group_size=args.group_size,
                         control_bits=args.quant_control_bits,
                         control_group_size=args.quant_control_group_size,
                         use_ef=args.use_ef, ef_control=args.ef_control)
            for client in selected_clients
        ]
        server.step(updates, args.eta_global)
        accuracy, test_loss = evaluate(server.model, test_loader, device)
        train_loss = fmean(update.loss for update in updates)
        cumulative_uplink = round_number * selected_count * upload_bits
        writer.writerow([seed, round_number, train_loss, test_loss, accuracy, cumulative_uplink])
        output.flush()
        print(f"Seed {seed} | Round {round_number} | Accuracy {accuracy:.2%} | "
              f"Uplink {cumulative_uplink / 8e6:.3f} MB", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["MNIST", "CIFAR10", "Shakespeare"], default="MNIST")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--shakespeare-dir", type=Path)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eta-local", type=float, default=0.02)
    parser.add_argument("--eta-global", type=float, default=1.0)
    parser.add_argument("--noniid", action="store_true", help="Use a Dirichlet image partition.")
    parser.add_argument("--noniid-alpha", type=float, default=0.5)
    parser.add_argument("--c", type=float, default=1.0, help="Client participation fraction.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--quant-bits", type=int, choices=[1, 2, 4, 8], default=4,
                        help="Bit width for model-update uploads.")
    parser.add_argument("--group-size", type=int, default=64,
                        help="Group size for model-update uploads.")
    parser.add_argument("--quant-control-bits", type=int, choices=[1, 2, 4, 8], default=4,
                        help="Bit width for control updates and global-control broadcasts.")
    parser.add_argument("--quant-control-group-size", type=int, default=64,
                        help="Group size for control updates and global-control broadcasts.")
    parser.add_argument("--use-ef", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable residual error feedback for model-update uploads.")
    parser.add_argument("--ef-control", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable residual error feedback for control-variate uploads.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/metrics.csv"))
    args = parser.parse_args()

    for option in ("num_clients", "rounds", "local_epochs", "batch_size", "group_size",
                   "quant_control_group_size", "feature_dim", "eta_local", "eta_global",
                   "noniid_alpha"):
        value = getattr(args, option)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive and finite.")
    if not 0 < args.c <= 1:
        parser.error("--c must be in (0, 1].")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be in [0, 2**32).")
    if args.dataset == "Shakespeare" and args.noniid:
        parser.error("Shakespeare uses the client partitions in --shakespeare-dir.")
    return args


def main():
    args = parse_args()
    has_cuda = torch.cuda.is_available()
    if args.device == "cuda" and not has_cuda:
        raise SystemExit("CUDA is unavailable. Select --device cpu or install a CUDA-enabled PyTorch build.")
    device = torch.device(("cuda" if has_cuda else "cpu") if args.device == "auto" else args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seed", "round", "train_loss", "test_loss", "accuracy", "cumulative_uplink_bits"])
        for seed in args.seeds:
            run(args, seed, writer, output, device)


if __name__ == "__main__":
    main()
