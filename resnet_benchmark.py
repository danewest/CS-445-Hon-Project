# ResNet file I/O testing script. Writing was assisted using ChatGPT.

import argparse
import csv
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models

# initial classes
class SyntheticImageDataset(Dataset):
    """
    Synthetic dataset for measuring how I/O behavior affects ResNet training.

    Modes:
    - memory: tensors are pre-generated and kept in RAM
    - cpu_generate: each sample is generated on demand on CPU

    Optional knobs:
    - io_delay_ms: sleeps per sample to simulate slow storage / preprocessing
    - extra_cpu_work: adds CPU-side tensor ops to simulate expensive transforms
    """

    def __init__(
        self,
        size: int,
        num_classes: int = 1000,
        image_size: int = 224,
        mode: str = "memory",
        io_delay_ms: float = 0.0,
        extra_cpu_work: int = 0,
        seed: int = 42,
    ):
        self.size = size
        self.num_classes = num_classes
        self.image_size = image_size
        self.mode = mode
        self.io_delay_ms = io_delay_ms
        self.extra_cpu_work = extra_cpu_work
        self.seed = seed

        g = torch.Generator().manual_seed(seed)

        if self.mode == "memory":
            self.images = torch.randn(
                size, 3, image_size, image_size, generator=g, dtype=torch.float32
            )
            self.labels = torch.randint(
                low=0, high=num_classes, size=(size,), generator=g, dtype=torch.long
            )
        elif self.mode == "cpu_generate":
            self.images = None
            self.labels = None
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        if self.io_delay_ms > 0:
            time.sleep(self.io_delay_ms / 1000.0)

        if self.mode == "memory":
            image = self.images[idx]
            label = self.labels[idx]
        else:
            local_seed = self.seed + idx
            g = torch.Generator().manual_seed(local_seed)
            image = torch.randn(
                3, self.image_size, self.image_size, generator=g, dtype=torch.float32
            )
            label = torch.randint(
                low=0, high=self.num_classes, size=(1,), generator=g, dtype=torch.long
            ).item()

        if self.extra_cpu_work > 0:
            x = image
            for _ in range(self.extra_cpu_work):
                x = x * 1.0001 + 0.0001
                x = torch.clamp(x, -3.0, 3.0)
            image = x

        return image, label


@dataclass
class BatchMetrics:
    epoch: int
    batch_idx: int
    batch_size: int
    data_time_s: float
    h2d_time_s: float
    compute_time_s: float
    total_step_time_s: float
    loss: float


@dataclass
class EpochMetrics:
    epoch: int
    avg_data_time_s: float
    avg_h2d_time_s: float
    avg_compute_time_s: float
    avg_total_step_time_s: float
    total_epoch_time_s: float
    samples_per_second: float

# random seed setting for different runs so it is not the same each time
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# model builder function
def build_model(model_name: str, num_classes: int):
    if model_name == "resnet18":
        model = models.resnet18(weights=None, num_classes=num_classes)
    elif model_name == "resnet34":
        model = models.resnet34(weights=None, num_classes=num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


# dataloader buiilder function
def make_dataloader(args):
    dataset = SyntheticImageDataset(
        size=args.dataset_size,
        num_classes=args.num_classes,
        image_size=args.image_size,
        mode=args.dataset_mode,
        io_delay_ms=args.io_delay_ms,
        extra_cpu_work=args.extra_cpu_work,
        seed=args.seed,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0 and args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=True,
    )
    return loader


def save_batch_metrics(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def save_epoch_metrics(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


# benchmarking
def main():
    parser = argparse.ArgumentParser(description="Benchmark I/O effects on ResNet training.")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dataset-size", type=int, default=2048)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--dataset-mode", type=str, default="memory", choices=["memory", "cpu_generate"])
    parser.add_argument("--io-delay-ms", type=float, default=0.0)
    parser.add_argument("--extra-cpu-work", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Create the seed
    set_seed(args.seed)

    # Checks for and uses GPU if there is a CUDA-compatible/NVIDIA one available
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    if use_cuda:
        torch.backends.cudnn.benchmark = True

    # build/initialize the ResNet model and other tools
    model = build_model(args.model, args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and use_cuda))

    loader = make_dataloader(args)

    run_name = args.run_name or (
        f"{args.model}_mode-{args.dataset_mode}_delay-{args.io_delay_ms}ms_"
        f"cpuwork-{args.extra_cpu_work}_workers-{args.num_workers}_"
        f"pin-{int(args.pin_memory)}_bs-{args.batch_size}"
    )
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_rows = []
    epoch_rows = []

    print("=" * 80)
    print("Run configuration")
    for k, v in sorted(vars(args).items()):
        print(f"{k}: {v}")
    print("=" * 80)

    # train the model(s), track the times for training, save the batch and epoch metrics
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()

        data_times = []
        h2d_times = []
        compute_times = []
        step_times = []

        iterator_start = time.perf_counter()

        for batch_idx, (images, labels) in enumerate(loader, start=1):
            step_start = time.perf_counter()
            data_time = step_start - iterator_start

            h2d_start = time.perf_counter()
            if use_cuda:
                images = images.to(device, non_blocking=args.pin_memory)
                labels = labels.to(device, non_blocking=args.pin_memory)
                torch.cuda.synchronize()
            else:
                images = images.to(device)
                labels = labels.to(device)
            h2d_end = time.perf_counter()
            h2d_time = h2d_end - h2d_start

            compute_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(args.amp and use_cuda)):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if use_cuda:
                torch.cuda.synchronize()
            compute_end = time.perf_counter()
            compute_time = compute_end - compute_start

            total_step_time = time.perf_counter() - step_start

            data_times.append(data_time)
            h2d_times.append(h2d_time)
            compute_times.append(compute_time)
            step_times.append(total_step_time)

            batch_rows.append(
                BatchMetrics(
                    epoch=epoch,
                    batch_idx=batch_idx,
                    batch_size=args.batch_size,
                    data_time_s=data_time,
                    h2d_time_s=h2d_time,
                    compute_time_s=compute_time,
                    total_step_time_s=total_step_time,
                    loss=float(loss.item()),
                )
            )

            if batch_idx % 10 == 0 or batch_idx == 1:
                print(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(loader)} | "
                    f"data={data_time:.4f}s | h2d={h2d_time:.4f}s | "
                    f"compute={compute_time:.4f}s | total={total_step_time:.4f}s | "
                    f"loss={loss.item():.4f}"
                )

            iterator_start = time.perf_counter()

        epoch_time = time.perf_counter() - epoch_start
        samples_seen = len(loader) * args.batch_size
        samples_per_second = samples_seen / epoch_time if epoch_time > 0 else 0.0

        epoch_row = EpochMetrics(
            epoch=epoch,
            avg_data_time_s=sum(data_times) / len(data_times),
            avg_h2d_time_s=sum(h2d_times) / len(h2d_times),
            avg_compute_time_s=sum(compute_times) / len(compute_times),
            avg_total_step_time_s=sum(step_times) / len(step_times),
            total_epoch_time_s=epoch_time,
            samples_per_second=samples_per_second,
        )
        epoch_rows.append(epoch_row)

        print("-" * 80)
        print(
            f"Epoch {epoch} summary: avg_data={epoch_row.avg_data_time_s:.4f}s, "
            f"avg_h2d={epoch_row.avg_h2d_time_s:.4f}s, "
            f"avg_compute={epoch_row.avg_compute_time_s:.4f}s, "
            f"avg_total={epoch_row.avg_total_step_time_s:.4f}s, "
            f"epoch_time={epoch_row.total_epoch_time_s:.2f}s, "
            f"throughput={epoch_row.samples_per_second:.2f} samples/s"
        )
        print("-" * 80)

    save_batch_metrics(output_dir / "batch_metrics.csv", batch_rows)
    save_epoch_metrics(output_dir / "epoch_metrics.csv", epoch_rows)

    summary_path = output_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write("Run configuration\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")
        f.write("\nEpoch summaries\n")
        for row in epoch_rows:
            for k, v in asdict(row).items():
                f.write(f"{k}: {v}\n")
            f.write("\n")

    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    main()
