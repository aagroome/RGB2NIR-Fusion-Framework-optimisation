#!/usr/bin/env python3
import csv
import os
import re

JOB = "10158"
DATASETS = ["Canola", "Dry Bean", "Wheat"]
SCALES = ["4x", "8x", "32x"]
RESOLUTIONS = {"4x": "128x128", "8x": "64x64", "32x": "16x16"}
OUTPUT = "results_vs_paper.csv"

OUR_PARAMS_M = 0.059
EXISTING_PARAMS_M = 1.472
OUR_FLOPS_G = 2.137
EXISTING_FLOPS_G = 253.675

PAPER = {
    ("Canola", "128x128"): (34.25, 0.94),
    ("Dry Bean", "128x128"): (34.25, 0.96),
    ("Wheat", "128x128"): (34.41, 0.96),
    ("Canola", "64x64"): (31.81, 0.92),
    ("Dry Bean", "64x64"): (31.83, 0.94),
    ("Wheat", "64x64"): (31.56, 0.94),
    ("Canola", "16x16"): (29.64, 0.92),
    ("Dry Bean", "16x16"): (29.63, 0.93),
    ("Wheat", "16x16"): (29.90, 0.93),
}

FIELDS = [
    "Dataset", "Resolution",
    "Our_PSNR", "Our_SSIM", "Paper_PSNR", "Paper_SSIM",
    "Our_Params_M", "Existing_Params_M",
    "Our_FLOPs_G", "Existing_FLOPs_G",
]

rows = []
for task in range(9):
    path = f"runs/train_fuse_{JOB}_{task}.out"
    dataset = DATASETS[task // 3]
    scale = SCALES[task % 3]

    if not os.path.exists(path):
        continue

    best = None
    epoch = None
    ssim = None
    with open(path, errors="ignore") as f:
        for line in f:
            m = re.match(r"Dataset:\s*(\w+)\s*$", line)
            if m:
                dataset = {"Drybean": "Dry Bean"}.get(m.group(1), m.group(1))

            m = re.match(r"Scale:\s*(\S+)\s*$", line)
            if m and m.group(1) in RESOLUTIONS:
                scale = m.group(1)

            m = re.search(
                r"Epoch (\d+)/\d+,.*?PSNR:\s*([-\d.]+|nan),\s*SSIM:\s*([-\d.]+|nan)",
                line,
            )
            if m:
                epoch = int(m.group(1))
                ssim = m.group(3)

            if "[SAVED]" in line:
                b = re.search(r"PSNR:\s*([-\d.]+|nan)", line)
                if b and epoch is not None:
                    best = (b.group(1), ssim)

    if not best:
        continue

    resolution = RESOLUTIONS[scale]
    our_psnr = float(best[0])
    our_ssim = float(best[1])
    paper_psnr, paper_ssim = PAPER[(dataset, resolution)]

    rows.append([
        dataset, resolution,
        f"{our_psnr:.2f}", f"{our_ssim:.4f}",
        f"{paper_psnr:.2f}", f"{paper_ssim:.2f}",
        f"{OUR_PARAMS_M:.3f}", f"{EXISTING_PARAMS_M:.3f}",
        f"{OUR_FLOPS_G:.3f}", f"{EXISTING_FLOPS_G:.3f}",
    ])

RESOLUTION_ORDER = {"128x128": 0, "64x64": 1, "16x16": 2}
DATASET_ORDER = {"Canola": 0, "Dry Bean": 1, "Wheat": 2}

rows.sort(key=lambda r: (RESOLUTION_ORDER[r[1]], DATASET_ORDER[r[0]]))

with open(OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(FIELDS)
    writer.writerows(rows)

with open(OUTPUT, newline="") as f:
    print(f.read(), end="")
