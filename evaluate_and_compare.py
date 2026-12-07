#!/usr/bin/env python3
"""Evaluate the fixed SpectralLPIENet against the original repo (legacy MIRNet) baseline.

For every dataset/scale pair this loads the freshly trained spectral checkpoint and
the original repo's legacy checkpoint, evaluates both on the same test split with
identical metric code, and writes results_final_comparison.csv.
"""

import csv
import os

import torch
import torch.nn.functional as F
from torchmetrics.functional import structural_similarity_index_measure
from torch.utils.data import DataLoader
from torchvision import transforms

from arch.fused_arch import MIRNetFused as LegacyMIRNetFused
from arch.new_fused_arch import MIRNetFused as SpectralMIRNetFused
from dataloader_test import TriplePairedDataset

try:
    from thop import profile as thop_profile
except Exception:  # pragma: no cover - thop should be present on the cluster
    thop_profile = None


DATASETS = ["Canola", "Drybean", "Wheat"]
SCALES = ["4x", "8x", "32x"]
RESOLUTIONS = {"4x": "128x128", "8x": "64x64", "32x": "16x16"}
TEST_FOLDERS = {
    "4x": "upscaled_images",
    "8x": "upscaled_images_8x",
    "32x": "upscaled_images_32x",
}

PAPER = {
    ("Canola", "128x128"): (34.25, 0.94),
    ("Drybean", "128x128"): (34.25, 0.96),
    ("Wheat", "128x128"): (34.41, 0.96),
    ("Canola", "64x64"): (31.81, 0.92),
    ("Drybean", "64x64"): (31.83, 0.94),
    ("Wheat", "64x64"): (31.56, 0.94),
    ("Canola", "16x16"): (29.64, 0.92),
    ("Drybean", "16x16"): (29.63, 0.93),
    ("Wheat", "16x16"): (29.90, 0.93),
}

DATA_ROOT = os.environ.get("DATA_ROOT", "RGB-NIR-Fusion-Dataset")
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", "trained_weights")
OUTPUT = os.environ.get("OUTPUT", "results_final_comparison.csv")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1


def load_state(model, checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)


def build_loader(dataset, scale):
    test_root = os.path.join(DATA_ROOT, dataset, "Test")
    return TriplePairedDataset(
        os.path.join(test_root, "RGB"),
        os.path.join(test_root, TEST_FOLDERS[scale]),
        os.path.join(test_root, "NIR"),
        transform=transforms.ToTensor(),
        training=False,
    )


def evaluate(dataset, scale, checkpoint, legacy):
    model = (LegacyMIRNetFused() if legacy else SpectralMIRNetFused()).to(DEVICE).eval()
    load_state(model, checkpoint)

    loader = DataLoader(build_loader(dataset, scale), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    psnr_values = []
    ssim_values = []

    with torch.no_grad():
        for rgb, nir_up, nir_gt, _ in loader:
            rgb = rgb.to(DEVICE, non_blocking=True)
            nir_up = nir_up.to(DEVICE, non_blocking=True)
            nir_gt = nir_gt.to(DEVICE, non_blocking=True)

            if legacy:
                nir_up = nir_up.repeat(1, 3, 1, 1)
                nir_gt = nir_gt.repeat(1, 3, 1, 1)

            out = model(rgb, nir_up).clamp(0, 1)
            mse = torch.mean((out - nir_gt) ** 2)
            psnr_values.append((20 * torch.log10(1.0 / torch.sqrt(mse))).item())
            ssim_values.append(
                structural_similarity_index_measure(out, nir_gt, data_range=1.0).item()
            )

    def summarize(values):
        tensor = torch.tensor(values, dtype=torch.float64)
        return {
            "mean": tensor.mean().item(),
            "min": tensor.min().item(),
            "max": tensor.max().item(),
            "std": tensor.std(unbiased=False).item(),
        }

    return {
        "n": len(loader.dataset),
        "psnr": summarize(psnr_values),
        "ssim": summarize(ssim_values),
    }


def model_cost(legacy):
    if thop_profile is None:
        return float("nan"), float("nan")
    model = (LegacyMIRNetFused() if legacy else SpectralMIRNetFused()).to(DEVICE).eval()
    rgb = torch.randn(1, 3, 512, 512, device=DEVICE)
    nir = torch.randn(1, 3 if legacy else 1, 512, 512, device=DEVICE)
    flops, params = thop_profile(model, inputs=(rgb, nir), verbose=False)
    return params / 1e6, flops / 1e9


def legacy_checkpoint(dataset):
    # The original repo used no scale suffix for the 4x (upscaled_images) weights.
    return os.path.join(WEIGHTS_DIR, f"fused_model_{dataset.lower()}.pth")


def legacy_checkpoint_scaled(dataset, scale):
    if scale == "4x":
        return legacy_checkpoint(dataset)
    return os.path.join(WEIGHTS_DIR, f"fused_model_{dataset.lower()}_{scale}.pth")


def fmt(stats, key):
    return f"{stats[key]['mean']:.2f} +/- {stats[key]['std']:.2f}"


def main():
    print(f"Device: {DEVICE}", flush=True)
    new_params, new_flops = model_cost(legacy=False)
    old_params, old_flops = model_cost(legacy=True)
    print(
        f"New params: {new_params:.3f}M | FLOPs: {new_flops:.3f}G | "
        f"Legacy params: {old_params:.3f}M | FLOPs: {old_flops:.3f}G",
        flush=True,
    )

    fields = [
        "Dataset", "Scale", "Resolution",
        "New_PSNR_mean", "New_PSNR_std", "New_SSIM_mean", "New_SSIM_std",
        "Legacy_PSNR_mean", "Legacy_PSNR_std", "Legacy_SSIM_mean", "Legacy_SSIM_std",
        "Paper_PSNR", "Paper_SSIM",
        "dPSNR_new_minus_legacy", "dSSIM_new_minus_legacy",
        "New_Params_M", "Legacy_Params_M", "New_FLOPs_G", "Legacy_FLOPs_G",
    ]
    rows = []

    for dataset in DATASETS:
        for scale in SCALES:
            new_ckpt = os.path.join(WEIGHTS_DIR, f"spectral_fused_{dataset.lower()}_{scale}.pth")
            old_ckpt = legacy_checkpoint_scaled(dataset, scale)
            resolution = RESOLUTIONS[scale]

            if not os.path.exists(new_ckpt):
                print(f"[SKIP] missing new checkpoint: {new_ckpt}", flush=True)
                continue
            if not os.path.exists(old_ckpt):
                print(f"[SKIP] missing legacy checkpoint: {old_ckpt}", flush=True)
                continue

            print(f"\n=== {dataset} | {scale} ({resolution}) ===", flush=True)
            new_stats = evaluate(dataset, scale, new_ckpt, legacy=False)
            old_stats = evaluate(dataset, scale, old_ckpt, legacy=True)

            paper_psnr, paper_ssim = PAPER.get((dataset, resolution), (float("nan"), float("nan")))
            d_psnr = new_stats["psnr"]["mean"] - old_stats["psnr"]["mean"]
            d_ssim = new_stats["ssim"]["mean"] - old_stats["ssim"]["mean"]

            print(
                f"  New    : PSNR {fmt(new_stats, 'psnr')} | SSIM {fmt(new_stats, 'ssim')}",
                flush=True,
            )
            print(
                f"  Legacy : PSNR {fmt(old_stats, 'psnr')} | SSIM {fmt(old_stats, 'ssim')}",
                flush=True,
            )
            print(
                f"  Paper  : PSNR {paper_psnr:.2f} | SSIM {paper_ssim:.2f} | "
                f"delta(new-legacy) PSNR {d_psnr:+.2f} SSIM {d_ssim:+.4f}",
                flush=True,
            )

            rows.append([
                dataset, scale, resolution,
                f"{new_stats['psnr']['mean']:.2f}", f"{new_stats['psnr']['std']:.2f}",
                f"{new_stats['ssim']['mean']:.4f}", f"{new_stats['ssim']['std']:.4f}",
                f"{old_stats['psnr']['mean']:.2f}", f"{old_stats['psnr']['std']:.2f}",
                f"{old_stats['ssim']['mean']:.4f}", f"{old_stats['ssim']['std']:.4f}",
                f"{paper_psnr:.2f}", f"{paper_ssim:.2f}",
                f"{d_psnr:+.2f}", f"{d_ssim:+.4f}",
                f"{new_params:.3f}", f"{old_params:.3f}",
                f"{new_flops:.3f}", f"{old_flops:.3f}",
            ])

    with open(OUTPUT, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)

    print(f"\nWrote {OUTPUT} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
