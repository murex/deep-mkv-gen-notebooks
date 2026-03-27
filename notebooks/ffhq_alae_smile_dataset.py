from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from transformers import AutoProcessor, CLIPModel

try:
    from notebooks.vendor_alae import Generator, Model, lreq
except ModuleNotFoundError:
    from vendor_alae import Generator, Model, lreq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data" / "ffhq_alae_public"
DEFAULT_ARTIFACT_DIR = ROOT / "notebook_runs" / "ffhq_alae_women_smile_dataset"

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
ALAE_CHECKPOINT_URL = "https://alaeweights.s3.us-east-2.amazonaws.com/ffhq/model_157.pth"
PUBLIC_GDRIVE_URLS = {
    "latents": "https://drive.google.com/uc?id=1ENhiTRsHtSjIjoRu1xYprcpNd8M9aVu8",
    "gender": "https://drive.google.com/uc?id=1SEdsmQGL3mOok1CPTBEfc_O1750fGRtf",
}

SMILE_PROMPTS = [
    "a studio portrait of a woman with a very big smile",
    "a close-up photo of a woman grinning broadly",
    "a headshot of a happy woman smiling widely",
    "a portrait of a woman laughing with teeth visible",
]

NEUTRAL_PROMPTS = [
    "a studio portrait of a woman with a neutral expression",
    "a close-up photo of a woman not smiling",
    "a headshot of a serious woman",
    "a portrait of a woman with a blank face",
]


def choose_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


@dataclass
class FFHQALAESmileDatasetConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR
    random_seed: int = 7
    keep_per_group: int = 10_000
    decode_batch_size: int = 4
    clip_downsample_size: int = 256
    preview_count: int = 6
    noise_mode: str = "none"
    device: str = "cpu"

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def to_manifest(self) -> dict[str, Any]:
        out = asdict(self)
        out["data_root"] = str(self.data_root)
        out["artifact_dir"] = str(self.artifact_dir)
        return out


@dataclass
class ClipBundle:
    model: CLIPModel
    processor: Any
    smile_proto: torch.Tensor
    neutral_proto: torch.Tensor
    device: str


@dataclass
class AlaeGeneratorBundle:
    generator: Generator
    device: str
    layer_count: int
    num_style_layers: int
    noise_arg: bool | str


@dataclass
class AlaeModelBundle:
    model: Model
    device: str
    layer_count: int
    num_style_layers: int
    noise_arg: bool | str


@dataclass
class FemaleLatentSelection:
    female_indices: torch.Tensor
    female_latents: torch.Tensor
    female_smile_scores: torch.Tensor
    smiling_indices: torch.Tensor
    smiling_latents: torch.Tensor
    smiling_scores: torch.Tensor
    nonsmiling_indices: torch.Tensor
    nonsmiling_latents: torch.Tensor
    nonsmiling_scores: torch.Tensor


def make_config(device: str | None = None) -> FFHQALAESmileDatasetConfig:
    cfg = FFHQALAESmileDatasetConfig(device=device or choose_device())
    cfg.ensure_dirs()
    return cfg


def ensure_public_assets(cfg: FFHQALAESmileDatasetConfig) -> dict[str, Path]:
    cfg.ensure_dirs()
    paths = {
        "latents": cfg.data_root / "latents.npy",
        "gender": cfg.data_root / "gender.npy",
        "checkpoint": cfg.data_root / "model_157.pth",
    }
    for key, url in PUBLIC_GDRIVE_URLS.items():
        _download_public_file(url, paths[key])
    ensure_alae_checkpoint(cfg)
    return paths


def ensure_alae_checkpoint(cfg: FFHQALAESmileDatasetConfig) -> Path:
    cfg.ensure_dirs()
    checkpoint_path = cfg.data_root / "model_157.pth"
    _download_public_file(ALAE_CHECKPOINT_URL, checkpoint_path)
    return checkpoint_path


def load_public_latents_and_gender(
    cfg: FFHQALAESmileDatasetConfig,
) -> tuple[torch.Tensor, np.ndarray]:
    paths = ensure_public_assets(cfg)
    latents = np.load(paths["latents"], mmap_mode="r")
    gender = np.load(paths["gender"], allow_pickle=True)
    return torch.from_numpy(np.asarray(latents, dtype=np.float32)), np.asarray(gender)


def select_female_latents(
    latents: torch.Tensor,
    gender: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = np.asarray(gender).astype(str)
    female_mask = labels == "female"
    female_indices = torch.from_numpy(np.flatnonzero(female_mask).astype(np.int64))
    female_latents = latents[female_indices].float().contiguous()
    return female_latents, female_indices


def load_alae_generator_bundle(
    cfg: FFHQALAESmileDatasetConfig,
) -> AlaeGeneratorBundle:
    model_bundle = load_alae_model_bundle(cfg)
    return AlaeGeneratorBundle(
        generator=model_bundle.model.decoder,
        device=model_bundle.device,
        layer_count=model_bundle.layer_count,
        num_style_layers=model_bundle.num_style_layers,
        noise_arg=model_bundle.noise_arg,
    )


def load_alae_model_bundle(
    cfg: FFHQALAESmileDatasetConfig,
) -> AlaeModelBundle:
    checkpoint_path = ensure_alae_checkpoint(cfg)
    lreq.use_implicit_lreq.set(True)
    try:
        from notebooks.vendor_alae import tracker as vendor_tracker
    except ModuleNotFoundError:
        from vendor_alae import tracker as vendor_tracker
    sys.modules.setdefault("tracker", vendor_tracker)
    model = Model(
        startf=16,
        maxf=512,
        layer_count=9,
        latent_size=512,
        truncation_psi=0.7,
        truncation_cutoff=8,
        mapping_layers=8,
        channels=3,
        generator="GeneratorDefault",
        encoder="EncoderDefault",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.decoder.load_state_dict(checkpoint["models"]["generator_s"], strict=False)
    model.encoder.load_state_dict(checkpoint["models"]["discriminator_s"], strict=False)
    model.mapping_d.load_state_dict(checkpoint["models"]["mapping_tl_s"], strict=False)
    model.mapping_f.load_state_dict(checkpoint["models"]["mapping_fl_s"], strict=False)
    model.dlatent_avg.load_state_dict(checkpoint["models"]["dlatent_avg"], strict=False)
    model.eval()
    model.requires_grad_(False)
    model = model.to(cfg.device)
    noise_arg: bool | str
    if cfg.noise_mode == "none":
        noise_arg = False
    elif cfg.noise_mode == "batch_constant":
        noise_arg = "batch_constant"
    else:
        noise_arg = True
    return AlaeModelBundle(
        model=model,
        device=cfg.device,
        layer_count=9,
        num_style_layers=18,
        noise_arg=noise_arg,
    )


def load_clip_bundle(device: str) -> ClipBundle:
    processor = AutoProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    model.eval()
    with torch.inference_mode():
        smile_proto = _encode_text_prompts(model, processor, SMILE_PROMPTS, device)
        neutral_proto = _encode_text_prompts(model, processor, NEUTRAL_PROMPTS, device)
    return ClipBundle(
        model=model,
        processor=processor,
        smile_proto=smile_proto,
        neutral_proto=neutral_proto,
        device=device,
    )


def load_or_compute_female_smile_scores(
    cfg: FFHQALAESmileDatasetConfig,
    female_latents: torch.Tensor,
    *,
    alae_bundle: AlaeGeneratorBundle,
    clip_bundle: ClipBundle,
) -> torch.Tensor:
    cache_path = cfg.artifact_dir / "female_smile_scores.npy"
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (int(female_latents.shape[0]),):
            print(f"Loaded cached female smile scores from {cache_path}")
            return torch.from_numpy(cached.astype(np.float32))
        print(
            f"Ignoring cached female smile scores at {cache_path} because "
            f"shape {cached.shape} does not match {(int(female_latents.shape[0]),)}"
        )

    scores = score_alae_latents_with_clip(
        female_latents,
        alae_bundle=alae_bundle,
        clip_bundle=clip_bundle,
        decode_batch_size=cfg.decode_batch_size,
        clip_downsample_size=cfg.clip_downsample_size,
        label="female latents",
    )
    np.save(cache_path, scores.numpy().astype(np.float32))
    print(f"Saved female smile scores to {cache_path}")
    return scores


def score_alae_latents_with_clip(
    latents: torch.Tensor,
    *,
    alae_bundle: AlaeGeneratorBundle,
    clip_bundle: ClipBundle,
    decode_batch_size: int,
    clip_downsample_size: int,
    label: str,
) -> torch.Tensor:
    scores: list[torch.Tensor] = []
    total = int(latents.shape[0])
    for start in range(0, total, int(decode_batch_size)):
        end = min(start + int(decode_batch_size), total)
        batch_latents = latents[start:end]
        decoded = _decode_alae_batch(batch_latents, alae_bundle)
        if int(clip_downsample_size) > 0:
            decoded = F.interpolate(
                decoded,
                size=(int(clip_downsample_size), int(clip_downsample_size)),
                mode="bilinear",
                align_corners=False,
            )
        batch_scores = _score_image_tensor_batch(decoded, clip_bundle)
        scores.append(batch_scores)
        print(f"{label}: scored {end}/{total}")
    return torch.cat(scores, dim=0)


def _decode_alae_batch(
    latents: torch.Tensor,
    alae_bundle: AlaeGeneratorBundle,
) -> torch.Tensor:
    styles = latents.to(alae_bundle.device, dtype=torch.float32)
    styles = styles[:, None, :].repeat(1, int(alae_bundle.num_style_layers), 1)
    with torch.inference_mode():
        decoded = alae_bundle.generator(
            styles,
            int(alae_bundle.layer_count) - 1,
            1.0,
            alae_bundle.noise_arg,
        )
    decoded = ((decoded + 1.0) * 0.5).clamp(0.0, 1.0)
    return decoded.detach().cpu()


def decode_alae_latents(
    latents: torch.Tensor,
    *,
    alae_bundle: AlaeGeneratorBundle,
    batch_size: int,
    label: str,
) -> torch.Tensor:
    images: list[torch.Tensor] = []
    total = int(latents.shape[0])
    for start in range(0, total, int(batch_size)):
        end = min(start + int(batch_size), total)
        images.append(_decode_alae_batch(latents[start:end], alae_bundle))
        print(f"{label}: decoded {end}/{total}")
    return torch.cat(images, dim=0)


def preprocess_pil_images_for_alae(
    images: list[Image.Image],
    *,
    image_size: int = 1024,
) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for image in images:
        rgb = image.convert("RGB")
        width, height = rgb.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        tensor = TF.pil_to_tensor(cropped).float() / 255.0
        tensor = TF.resize(tensor, [int(image_size), int(image_size)], antialias=True)
        tensors.append(tensor)
    return torch.stack(tensors, dim=0)


def encode_alae_images(
    image_tensors: torch.Tensor,
    *,
    alae_bundle: AlaeModelBundle,
    batch_size: int,
    label: str,
) -> torch.Tensor:
    latents: list[torch.Tensor] = []
    total = int(image_tensors.shape[0])
    for start in range(0, total, int(batch_size)):
        end = min(start + int(batch_size), total)
        batch = image_tensors[start:end].to(alae_bundle.device)
        batch = (batch * 2.0) - 1.0
        with torch.inference_mode():
            z, _ = alae_bundle.model.encode(batch, int(alae_bundle.layer_count) - 1, 1.0)
        latents.append(z[:, 0].detach().cpu())
        print(f"{label}: encoded {end}/{total}")
    return torch.cat(latents, dim=0)


def decode_alae_codes_with_model(
    latents: torch.Tensor,
    *,
    alae_bundle: AlaeModelBundle,
    batch_size: int,
    label: str,
) -> torch.Tensor:
    generator_bundle = AlaeGeneratorBundle(
        generator=alae_bundle.model.decoder,
        device=alae_bundle.device,
        layer_count=alae_bundle.layer_count,
        num_style_layers=alae_bundle.num_style_layers,
        noise_arg=alae_bundle.noise_arg,
    )
    return decode_alae_latents(
        latents,
        alae_bundle=generator_bundle,
        batch_size=batch_size,
        label=label,
    )


def reconstruction_metrics(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
) -> dict[str, float]:
    originals_f = originals.float()
    reconstructions_f = reconstructions.float()
    mse = float(torch.mean((originals_f - reconstructions_f) ** 2).item())
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    return {"mse": mse, "psnr_db": psnr}


def select_extreme_smile_groups(
    female_latents: torch.Tensor,
    female_indices: torch.Tensor,
    female_smile_scores: torch.Tensor,
    *,
    keep_per_group: int,
) -> FemaleLatentSelection:
    keep = min(int(keep_per_group), int(female_latents.shape[0]) // 2)
    smiling_order = torch.argsort(female_smile_scores, descending=True)[:keep]
    nonsmiling_order = torch.argsort(female_smile_scores, descending=False)[:keep]
    return FemaleLatentSelection(
        female_indices=female_indices.clone(),
        female_latents=female_latents.clone(),
        female_smile_scores=female_smile_scores.clone(),
        smiling_indices=female_indices[smiling_order].clone(),
        smiling_latents=female_latents[smiling_order].clone(),
        smiling_scores=female_smile_scores[smiling_order].clone(),
        nonsmiling_indices=female_indices[nonsmiling_order].clone(),
        nonsmiling_latents=female_latents[nonsmiling_order].clone(),
        nonsmiling_scores=female_smile_scores[nonsmiling_order].clone(),
    )


def plot_smile_score_histogram(
    female_smile_scores: torch.Tensor,
    *,
    smiling_scores: torch.Tensor | None = None,
    nonsmiling_scores: torch.Tensor | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(female_smile_scores.numpy(), bins=50, alpha=0.75, label="female latents")
    if smiling_scores is not None and int(smiling_scores.numel()) > 0:
        ax.axvline(float(smiling_scores.min().item()), color="tab:green", linestyle="--", linewidth=2)
    if nonsmiling_scores is not None and int(nonsmiling_scores.numel()) > 0:
        ax.axvline(float(nonsmiling_scores.max().item()), color="tab:red", linestyle="--", linewidth=2)
    ax.set_title("Female FFHQ ALAE smile score distribution")
    ax.set_xlabel("CLIP smile score")
    ax.set_ylabel("count")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.show()


def plot_image_grid(
    image_tensors: torch.Tensor,
    *,
    titles: list[str] | None = None,
) -> None:
    total = int(image_tensors.shape[0])
    cols = min(3, total)
    rows = (total + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes_array = np.atleast_1d(axes).reshape(rows, cols)
    for idx, ax in enumerate(axes_array.flat):
        ax.axis("off")
        if idx >= total:
            continue
        image = image_tensors[idx].permute(1, 2, 0).numpy()
        ax.imshow(np.clip(image, 0.0, 1.0))
        if titles is not None and idx < len(titles):
            ax.set_title(titles[idx])
    fig.tight_layout()
    plt.show()


def save_smile_dataset_artifacts(
    cfg: FFHQALAESmileDatasetConfig,
    selection: FemaleLatentSelection,
) -> dict[str, Path]:
    cfg.ensure_dirs()
    latents = torch.cat([selection.nonsmiling_latents, selection.smiling_latents], dim=0).cpu().numpy().astype(np.float32)
    smile_attr = np.concatenate(
        [
            np.zeros(int(selection.nonsmiling_latents.shape[0]), dtype=np.int64),
            np.ones(int(selection.smiling_latents.shape[0]), dtype=np.int64),
        ],
        axis=0,
    )
    smile_scores = torch.cat([selection.nonsmiling_scores, selection.smiling_scores], dim=0).cpu().numpy().astype(np.float32)
    ffhq_indices = torch.cat([selection.nonsmiling_indices, selection.smiling_indices], dim=0).cpu().numpy().astype(np.int64)

    paths = {
        "latents": cfg.artifact_dir / "ffhq_alae_women_smile_latents.npy",
        "smile_attr": cfg.artifact_dir / "ffhq_alae_women_smile_attr.npy",
        "smile_scores": cfg.artifact_dir / "ffhq_alae_women_smile_scores.npy",
        "ffhq_indices": cfg.artifact_dir / "ffhq_alae_women_smile_ffhq_indices.npy",
        "nonsmiling_latents": cfg.artifact_dir / "ffhq_alae_women_nonsmiling_latents.npy",
        "smiling_latents": cfg.artifact_dir / "ffhq_alae_women_smiling_latents.npy",
        "manifest": cfg.artifact_dir / "ffhq_alae_women_smile_manifest.json",
    }

    np.save(paths["latents"], latents)
    np.save(paths["smile_attr"], smile_attr)
    np.save(paths["smile_scores"], smile_scores)
    np.save(paths["ffhq_indices"], ffhq_indices)
    np.save(paths["nonsmiling_latents"], selection.nonsmiling_latents.cpu().numpy().astype(np.float32))
    np.save(paths["smiling_latents"], selection.smiling_latents.cpu().numpy().astype(np.float32))

    manifest = {
        "config": cfg.to_manifest(),
        "counts": {
            "female_total": int(selection.female_latents.shape[0]),
            "selected_smiling": int(selection.smiling_latents.shape[0]),
            "selected_nonsmiling": int(selection.nonsmiling_latents.shape[0]),
        },
        "score_thresholds": {
            "smiling_min": float(selection.smiling_scores.min().item()),
            "nonsmiling_max": float(selection.nonsmiling_scores.max().item()),
        },
        "paths": {key: str(value) for key, value in paths.items()},
        "public_urls": {
            **PUBLIC_GDRIVE_URLS,
            "checkpoint": ALAE_CHECKPOINT_URL,
        },
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2))
    return paths


def _score_image_tensor_batch(
    image_tensors: torch.Tensor,
    clip_bundle: ClipBundle,
) -> torch.Tensor:
    images_uint8 = (
        image_tensors.mul(255.0)
        .round()
        .clamp(0.0, 255.0)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    images = [Image.fromarray(image) for image in images_uint8]
    inputs = clip_bundle.processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(clip_bundle.device)
    with torch.inference_mode():
        image_features = _clip_feature_tensor(
            clip_bundle.model.get_image_features(pixel_values=pixel_values)
        )
        image_features = F.normalize(image_features, dim=-1)
        smile_sim = image_features @ clip_bundle.smile_proto.T
        neutral_sim = image_features @ clip_bundle.neutral_proto.T
        scores = (smile_sim - neutral_sim).squeeze(1).detach().cpu()
    return scores


def _encode_text_prompts(
    model: CLIPModel,
    processor: Any,
    prompts: list[str],
    device: str,
) -> torch.Tensor:
    inputs = processor(
        text=prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    text_features = _clip_feature_tensor(model.get_text_features(**inputs))
    text_features = F.normalize(text_features, dim=-1)
    prototype = text_features.mean(dim=0, keepdim=True)
    return F.normalize(prototype, dim=-1)


def _clip_feature_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output

    for attr_name in ("pooler_output", "text_embeds", "image_embeds"):
        value = getattr(output, attr_name, None)
        if torch.is_tensor(value):
            return value

    raise TypeError(
        "Expected a CLIP feature tensor or an output object containing one of "
        "{'pooler_output', 'text_embeds', 'image_embeds'}."
    )


def _download_public_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination

    gdown = _try_import_gdown()
    if gdown is not None and "drive.google.com" in url:
        gdown.download(url, str(destination), quiet=False)
        return destination

    if "drive.google.com" in url:
        _download_google_drive_with_requests(url, destination)
    else:
        _download_http_file(url, destination)
    return destination


def _download_http_file(url: str, destination: Path) -> None:
    temp_path = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(temp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temp_path.replace(destination)


def _download_google_drive_with_requests(url: str, destination: Path) -> None:
    file_id = _extract_google_drive_file_id(url)
    if file_id is None:
        raise ValueError(f"Could not parse Google Drive file id from {url}.")

    session = requests.Session()
    params = {"export": "download", "id": file_id}
    response = session.get("https://drive.google.com/uc", params=params, stream=True, timeout=60)
    response.raise_for_status()
    token = _find_google_drive_confirm_token(response)
    if token is not None:
        response.close()
        params["confirm"] = token
        response = session.get("https://drive.google.com/uc", params=params, stream=True, timeout=60)
        response.raise_for_status()

    temp_path = destination.with_suffix(destination.suffix + ".part")
    with open(temp_path, "wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    response.close()
    temp_path.replace(destination)


def _extract_google_drive_file_id(url: str) -> str | None:
    patterns = [
        r"[?&]id=([a-zA-Z0-9_-]+)",
        r"/d/([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match is not None:
            return match.group(1)
    return None


def _find_google_drive_confirm_token(response: requests.Response) -> str | None:
    if response.headers.get("content-disposition") is not None:
        return None
    if "application/octet-stream" in response.headers.get("content-type", ""):
        return None

    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value

    text = response.text
    patterns = [
        r"confirm=([0-9A-Za-z_]+)",
        r'name="confirm" value="([^"]+)"',
        r'"confirm":"([^"]+)"',
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match is not None:
            return match.group(1)
    return None


def _try_import_gdown():
    try:
        import gdown
    except Exception:
        return None
    return gdown
