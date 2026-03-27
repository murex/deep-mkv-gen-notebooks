from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch

from deep_mkv_gen.core import DeepMKVGen, sample, sample_with_snapshots

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "notebook_runs"


def choose_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _make_gaussian8_target(
    *,
    gen: torch.Generator,
    n_target_per_mode: int,
    radius: float,
    target_std: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = torch.linspace(0.0, 2.0 * math.pi, steps=9)[:-1]
    centers = torch.stack(
        [
            float(radius) * torch.cos(angles),
            float(radius) * torch.sin(angles),
        ],
        dim=1,
    )
    target_chunks = [
        center[None, :] + float(target_std) * torch.randn(int(n_target_per_mode), 2, generator=gen)
        for center in centers
    ]
    target = torch.cat(target_chunks, dim=0)
    return target.float(), centers.float()


def make_gaussian8_experiment(
    *,
    seed: int = 7,
    n_source: int = 4096,
    n_target_per_mode: int = 512,
    radius: float = 5.0,
    source_std: float = 1.0,
    target_std: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    source = float(source_std) * torch.randn(int(n_source), 2, generator=gen)
    target, centers = _make_gaussian8_target(
        gen=gen,
        n_target_per_mode=int(n_target_per_mode),
        radius=float(radius),
        target_std=float(target_std),
    )
    return source.float(), target, centers


def make_moons_to_gaussian8_experiment(
    *,
    seed: int = 7,
    n_source: int = 4096,
    n_target_per_mode: int = 512,
    radius: float = 5.0,
    moons_noise: float = 0.08,
    moons_scale: float = 2.0,
    moons_shift_x: float = -0.5,
    moons_shift_y: float = -0.25,
    target_std: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    n_upper = int(n_source) // 2
    n_lower = int(n_source) - n_upper

    theta_upper = math.pi * torch.rand(n_upper, generator=gen)
    theta_lower = math.pi * torch.rand(n_lower, generator=gen)

    upper = torch.stack([torch.cos(theta_upper), torch.sin(theta_upper)], dim=1)
    lower = torch.stack([1.0 - torch.cos(theta_lower), 0.5 - torch.sin(theta_lower)], dim=1)
    source = torch.cat([upper, lower], dim=0)
    source = float(moons_scale) * source
    source[:, 0] += float(moons_shift_x)
    source[:, 1] += float(moons_shift_y)
    if float(moons_noise) > 0.0:
        source = source + float(moons_noise) * torch.randn(source.shape, generator=gen)

    target, centers = _make_gaussian8_target(
        gen=gen,
        n_target_per_mode=int(n_target_per_mode),
        radius=float(radius),
        target_std=float(target_std),
    )
    return source.float(), target, centers

def six_snapshot_steps(N: int) -> list[int]:
    raw = [0, N // 5, 2 * N // 5, 3 * N // 5, 4 * N // 5, N]
    return sorted(set(int(s) for s in raw))


def plot_experiment_setup(
    source_samples: torch.Tensor,
    target_samples: torch.Tensor,
    centers: torch.Tensor,
    *,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(source_samples[:, 0], source_samples[:, 1], s=8, alpha=0.20, label="source: standard Gaussian")
    ax.scatter(target_samples[:, 0], target_samples[:, 1], s=8, alpha=0.20, label="target: 8-Gaussian ring")
    ax.scatter(centers[:, 0], centers[:, 1], s=80, marker="x", linewidths=2.0, label="target centers")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    plt.show()


def plot_stage_metrics(
    records: Sequence[object],
    *,
    title: str,
    fields: Sequence[str] = ("w2", "sw2_sq", "kl"),
    x_field: str = "steps_done",
) -> None:
    if len(fields) < 1:
        raise ValueError("fields must contain at least one record attribute name")

    steps = [getattr(rec, x_field) for rec in records]
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4))
    if len(fields) == 1:
        axes = [axes]

    for ax, field in zip(axes, fields):
        values = [getattr(rec, field) for rec in records]
        ax.plot(steps, values, marker="o")
        ax.set_xlabel(x_field)
        ax.set_ylabel(field)
        ax.set_title(field)
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_best_checkpoint_samples(
    model: DeepMKVGen,
    *,
    source_samples: torch.Tensor,
    target_samples: torch.Tensor,
    device: str,
    title: str,
    num_samples: int = 2048,
) -> None:
    gen = sample(
        model,
        num_samples=int(num_samples),
        batch_size=min(512, int(num_samples)),
        device=device,
        seed=1234,
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(source_samples[:, 0], source_samples[:, 1], s=6, alpha=0.15, label="source")
    ax.scatter(target_samples[:, 0], target_samples[:, 1], s=6, alpha=0.15, label="target")
    ax.scatter(gen[:, 0], gen[:, 1], s=8, alpha=0.35, label="best checkpoint samples")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    plt.show()


def plot_snapshots(
    model: DeepMKVGen,
    *,
    source_samples: torch.Tensor,
    target_samples: torch.Tensor,
    device: str,
    title: str,
    num_samples: int = 1024,
    snapshot_steps: Sequence[int],
) -> None:
    snapshots = sample_with_snapshots(
        model,
        num_samples=int(num_samples),
        snapshot_steps=[int(s) for s in snapshot_steps],
        batch_size=min(512, int(num_samples)),
        device=device,
        seed=4321,
    )
    ordered_steps = sorted(int(s) for s in snapshot_steps)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, step in zip(axes.ravel(), ordered_steps):
        snap = snapshots[step]
        ax.scatter(source_samples[:, 0], source_samples[:, 1], s=4, alpha=0.08, label="source")
        ax.scatter(target_samples[:, 0], target_samples[:, 1], s=4, alpha=0.08, label="target")
        ax.scatter(snap[:, 0], snap[:, 1], s=8, alpha=0.35, label=f"t step {step}")
        ax.set_title(f"step {step}")
        ax.set_aspect("equal")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
