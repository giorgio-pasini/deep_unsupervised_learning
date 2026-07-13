# coding=utf-8
"""Synthetic shapes dataset: 6 classes on a 32x32 canvas, grayscale or colour.

One shape per dark canvas, drawn with known generative factors (position, scale,
rotation, brightness, and — in colour mode — hue). Because the factors are known,
this doubles as a dSprites-style disentanglement benchmark: you can check whether
a VAE's latent axes actually recovered rotation or scale, not just whether it
reconstructs well.

A `--difficulty` knob fires corruptions independently per image (illumination
gradient, dots and scratches, occlusion, blur, Gaussian noise, salt-and-pepper,
contrast/brightness jitter), so one split holds pristine images, soft ones,
speckled ones and a few wrecks.

`--color` chooses how colour relates to the label, and the choice matters:
  none       grayscale, as before.
  per-class  each class has its own fixed hue (circle red, square green, ...).
             Classes become trivially separable — but note that colour then
             *leaks the label*: a model can score 100% off mean RGB without ever
             learning what a shape is. Great for demonstrating shortcut learning,
             bad if you want the network to learn form.
  random     hue sampled independently of the class, so colour is one more
             generative factor to disentangle and carries no label information.
`--color-jitter` perturbs the per-class hue so colour is informative but not a
perfect giveaway — the interesting middle ground.

Outputs, per split:
  data/shapes/{split}/{class}/{split}_{idx}.jpeg   browsable, ImageFolder-ready
  data/shapes/shapes_{split}.npz                   images/labels/factors arrays
  data/shapes/{split}_factors.csv                  one row per image

Note that JPEG is lossy: the on-disk JPEGs carry mild extra blocking artifacts
at 32x32 that the NPZ arrays do not (the NPZ stores the post-corruption,
pre-encoding image). Here that is one more corruption rather than a problem, but
the two are not bit-identical — pick one source of truth per experiment.
"""

import argparse
import colorsys
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["circle", "square", "triangle", "cross", "star", "bar"]
SUPERSAMPLE = 4  # draw big, downsample -> anti-aliased edges, real gray gradients

# One distinct hue per class (0-1, HSV). Spread evenly round the wheel so the six
# stay far apart even after jitter and JPEG chroma subsampling.
CLASS_HUES = {
    "circle": 0.00,    # red
    "square": 0.33,    # green
    "triangle": 0.60,  # blue
    "cross": 0.13,     # yellow-orange
    "star": 0.85,      # magenta
    "bar": 0.48,       # cyan
}

# Corruption model. Every corruption fires *independently per image* with its own
# probability `p`, and its magnitude is drawn from (lo, hi) then scaled by that
# image's `severity`. So a single split naturally contains pristine images, lightly
# blurred ones, speckled ones, and a few wrecks — rather than one uniform treatment.
# `severity` is drawn per image from (lo, hi) of the level's "severity" entry.
DIFFICULTY = {
    "clean": {"severity": (1.0, 1.0)},
    "mild": {
        "severity": (0.2, 1.0),
        "blur": {"p": 0.35, "lo": 0.2, "hi": 0.7},  # gaussian sigma, output pixels
        "noise": {"p": 0.40, "lo": 0.02, "hi": 0.08},  # gaussian sigma on a [0,1] image
        "dots": {"p": 0.30, "lo": 2, "hi": 6},  # background specks / short lines
        "contrast": {"p": 0.35, "lo": 0.80, "hi": 1.25},
        "brightness": {"p": 0.35, "lo": -0.10, "hi": 0.10},
    },
    "hard": {
        "severity": (0.3, 1.0),
        "gradient": {"p": 0.55, "lo": 0.15, "hi": 0.45},  # low-frequency illumination ramp
        "dots": {"p": 0.70, "lo": 3, "hi": 12},
        "occlusion": {"p": 0.45, "lo": 0.18, "hi": 0.38},  # patch size, as a fraction
        "blur": {"p": 0.55, "lo": 0.3, "hi": 1.3},
        "noise": {"p": 0.70, "lo": 0.04, "hi": 0.18},
        "salt_pepper": {"p": 0.45, "lo": 0.01, "hi": 0.06},  # fraction of pixels pinned to 0/1
        "contrast": {"p": 0.55, "lo": 0.55, "hi": 1.45},
        "brightness": {"p": 0.55, "lo": -0.20, "hi": 0.20},
    },
    # Deliberately bimodal: many images pass through untouched, a minority get hit
    # hard. Useful for robustness studies and for denoising-autoencoder targets.
    "mixed": {
        "severity": (0.0, 1.0),
        "gradient": {"p": 0.35, "lo": 0.10, "hi": 0.50},
        "dots": {"p": 0.45, "lo": 2, "hi": 14},
        "occlusion": {"p": 0.30, "lo": 0.15, "hi": 0.40},
        "blur": {"p": 0.40, "lo": 0.2, "hi": 1.4},
        "noise": {"p": 0.50, "lo": 0.02, "hi": 0.20},
        "salt_pepper": {"p": 0.30, "lo": 0.01, "hi": 0.07},
        "contrast": {"p": 0.40, "lo": 0.55, "hi": 1.50},
        "brightness": {"p": 0.40, "lo": -0.22, "hi": 0.22},
    },
}


def _fires(cfg, name, rng):
    """Does corruption `name` fire for this image? Returns its spec, or None."""
    spec = cfg.get(name)
    if spec is None or rng.random() >= spec["p"]:
        return None
    return spec


def _polygon(shape, radius, rotation):
    """Vertices of `shape` on a circle of `radius`, centred on the origin."""
    theta = math.radians(rotation)

    if shape == "square":
        angles = [theta + math.pi / 4 + i * math.pi / 2 for i in range(4)]
        return [(radius * math.cos(a), radius * math.sin(a)) for a in angles]

    if shape == "triangle":
        angles = [theta - math.pi / 2 + i * 2 * math.pi / 3 for i in range(3)]
        return [(radius * math.cos(a), radius * math.sin(a)) for a in angles]

    if shape == "star":  # 5-pointed: alternate outer and inner vertices
        pts = []
        for i in range(10):
            r = radius if i % 2 == 0 else radius * 0.42
            a = theta - math.pi / 2 + i * math.pi / 5
            pts.append((r * math.cos(a), r * math.sin(a)))
        return pts

    if shape == "cross":  # plus sign as a 12-gon, arm half-width = 0.32 * radius
        w = radius * 0.32
        base = [
            (-w, -radius), (w, -radius), (w, -w), (radius, -w), (radius, w), (w, w),
            (w, radius), (-w, radius), (-w, w), (-radius, w), (-radius, -w), (-w, -w),
        ]
    elif shape == "bar":  # thick rectangle; rotation makes it a line at any angle
        w, h = radius, radius * 0.28
        base = [(-w, -h), (w, -h), (w, h), (-w, h)]
    else:
        raise ValueError(f"unknown shape: {shape}")

    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return [(x * cos_t - y * sin_t, x * sin_t + y * cos_t) for x, y in base]


def render_shape(shape, factors, size, color=False):
    """Draw one shape as a float array in [0, 1]. Dark background, bright shape.

    Returns (H, W) in grayscale mode and (H, W, 3) in colour mode.
    """
    s = size * SUPERSAMPLE
    mode = "RGB" if color else "L"
    canvas = Image.new(mode, (s, s), 0)
    draw = ImageDraw.Draw(canvas)

    cx = (0.5 + factors["x"]) * s
    cy = (0.5 + factors["y"]) * s
    radius = factors["scale"] * s / 2

    if color:
        # Intensity rides on HSV value, so a dim shape is a dark version of the
        # same hue rather than a washed-out one.
        rgb = colorsys.hsv_to_rgb(factors["hue"], factors["saturation"], factors["intensity"])
        fill = tuple(int(round(c * 255)) for c in rgb)
    else:
        fill = int(round(factors["intensity"] * 255))

    if shape == "circle":
        # A circle is rotation-invariant, so `rotation` is unidentifiable for this
        # class — expect any disentanglement metric to be undefined for it.
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill)
    else:
        pts = [(cx + px, cy + py) for px, py in _polygon(shape, radius, factors["rotation"])]
        draw.polygon(pts, fill=fill)

    canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def corrupt(img, rng, cfg):
    """Corrupt one image. Each effect fires independently, so images vary a lot.

    Returns (image in [0,1], record of what actually fired) — the record goes into
    the CSV, so you can always tell which images were hit and how hard.
    """
    size = img.shape[0]
    color = img.ndim == 3
    sev = rng.uniform(*cfg["severity"])
    applied = {"severity": sev}

    # Low-frequency illumination ramp, so "background == 0" stops being a freebie.
    if spec := _fires(cfg, "gradient", rng):
        amp = rng.uniform(spec["lo"], spec["hi"]) * sev
        angle = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
        ramp = math.cos(angle) * xx + math.sin(angle) * yy
        ramp = ramp - ramp.mean()
        img = img + amp * (ramp[..., None] if color else ramp)
        applied["gradient"] = amp

    # Dots: distractor specks and short line segments scattered over the canvas.
    # In colour mode they take random hues, so they can't be filtered by colour alone.
    if spec := _fires(cfg, "dots", rng):
        n = max(1, int(round(rng.uniform(spec["lo"], spec["hi"]) * sev)))
        layer = Image.new("RGB" if color else "L", (size * 2, size * 2), 0)
        d = ImageDraw.Draw(layer)
        for _ in range(n):
            x, y = rng.uniform(0, size * 2, size=2)
            val = rng.uniform(0.35, 0.95)
            if color:
                rgb = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.9), val)
                fill = tuple(int(round(c * 255)) for c in rgb)
            else:
                fill = int(val * 255)
            if rng.random() < 0.6:  # a dot
                r = rng.uniform(1.0, 3.5)
                d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
            else:  # a short scratch
                dx, dy = rng.uniform(-10, 10, size=2)
                d.line([x, y, x + dx, y + dy], fill=fill, width=int(rng.integers(1, 3)))
        layer = np.asarray(layer.resize((size, size), Image.Resampling.LANCZOS))
        img = np.maximum(img, layer.astype(np.float32) / 255.0)
        applied["dots"] = n

    # Occlusion: knock a rectangular patch back down to background level.
    if spec := _fires(cfg, "occlusion", rng):
        frac = rng.uniform(spec["lo"], spec["hi"]) * sev
        w = max(2, int(size * frac * rng.uniform(0.7, 1.3)))
        h = max(2, int(size * frac * rng.uniform(0.7, 1.3)))
        x0 = int(rng.integers(0, max(1, size - w)))
        y0 = int(rng.integers(0, max(1, size - h)))
        img[y0 : y0 + h, x0 : x0 + w] = rng.uniform(0.0, 0.15)
        applied["occlusion"] = round(frac, 4)

    # Blur — some images stay razor sharp, others go soft.
    if spec := _fires(cfg, "blur", rng):
        sigma = rng.uniform(spec["lo"], spec["hi"]) * sev
        if sigma > 0.05:
            pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            img = np.asarray(pil.filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32) / 255.0
            applied["blur"] = sigma

    # Gaussian pixel noise.
    if spec := _fires(cfg, "noise", rng):
        sigma = rng.uniform(spec["lo"], spec["hi"]) * sev
        img = img + rng.normal(0.0, sigma, img.shape)
        applied["noise"] = sigma

    # Salt-and-pepper (impulse) noise. The mask is per *pixel*, not per channel, so
    # a hit blows out the whole pixel to black or white rather than tinting it.
    if spec := _fires(cfg, "salt_pepper", rng):
        p = rng.uniform(spec["lo"], spec["hi"]) * sev
        mask = rng.random(img.shape[:2])
        if color:
            mask = mask[..., None]
        img = np.where(mask < p / 2, 0.0, img)
        img = np.where(mask > 1 - p / 2, 1.0, img)
        applied["salt_pepper"] = p

    # Contrast / brightness jitter (independent of the per-shape intensity factor).
    if spec := _fires(cfg, "contrast", rng):
        c = 1.0 + (rng.uniform(spec["lo"], spec["hi"]) - 1.0) * sev
        img = (img - 0.5) * c + 0.5
        applied["contrast"] = c
    if spec := _fires(cfg, "brightness", rng):
        b = rng.uniform(spec["lo"], spec["hi"]) * sev
        img = img + b
        applied["brightness"] = b

    return np.clip(img, 0.0, 1.0).astype(np.float32), applied


def sample_hue(shape, color_mode, jitter, rng):
    """Hue for this image, per the colour mode. Returns None in grayscale mode."""
    if color_mode == "none":
        return None
    if color_mode == "random":
        # Independent of the class: colour carries no label information, and becomes
        # just another factor to disentangle.
        return float(rng.random())
    hue = CLASS_HUES[shape] + rng.normal(0.0, jitter)
    return float(hue % 1.0)


def generate_split(split, n_per_class, difficulty, size, seed, color_mode="none", jitter=0.0):
    """Build one split: images (uint8), labels, and the factor records."""
    rng = np.random.default_rng(seed)
    cfg = DIFFICULTY[difficulty]
    color = color_mode != "none"

    images, labels, records = [], [], []
    idx = 0
    for label, shape in enumerate(CLASSES):
        for _ in range(n_per_class):
            factors = {
                "x": rng.uniform(-0.15, 0.15),
                "y": rng.uniform(-0.15, 0.15),
                "scale": rng.uniform(0.40, 0.85),
                "rotation": rng.uniform(0, 360),
                # Wide, so the shape is sometimes bright and sometimes dim — a model
                # can't rely on absolute brightness to find it.
                "intensity": rng.uniform(0.50, 1.0),
            }
            if color:
                factors["hue"] = sample_hue(shape, color_mode, jitter, rng)
                factors["saturation"] = rng.uniform(0.55, 1.0)

            clean = render_shape(shape, factors, size, color=color)
            img, applied = corrupt(clean, rng, cfg)

            images.append((img * 255).astype(np.uint8))
            labels.append(label)
            records.append({
                "filename": f"{split}/{shape}/{split}_{idx:05d}.jpeg",
                "label": label,
                "shape": shape,
                **{k: round(v, 4) for k, v in factors.items()},
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in applied.items()},
            })
            idx += 1

    return np.stack(images), np.array(labels), records


def write_split(out_dir, split, images, labels, records, force):
    """Write JPEGs + NPZ + factors CSV. Skips the JPEGs if already complete."""
    split_dir = out_dir / split
    on_disk = sum(1 for _ in split_dir.glob("*/*.jpeg")) if split_dir.exists() else 0

    if on_disk == len(images) and not force:
        print(f"{split}: {on_disk} JPEGs already present, skipping export")
    else:
        for name in CLASSES:
            (split_dir / name).mkdir(parents=True, exist_ok=True)
        for img, rec in zip(images, records):
            Image.fromarray(img).save(out_dir / rec["filename"], quality=92)
        print(f"{split}: wrote {len(images)} JPEGs")

    factors = ["x", "y", "scale", "rotation", "intensity"]
    if "hue" in records[0]:
        factors += ["hue", "saturation"]
    np.savez_compressed(
        out_dir / f"shapes_{split}.npz",
        images=images,
        labels=labels,
        factors=np.array([[r[f] for f in factors] for r in records], dtype=np.float32),
        factor_names=np.array(factors),
        class_names=np.array(CLASSES),
    )

    fields = list(dict.fromkeys(k for r in records for k in r))
    with open(out_dir / f"{split}_factors.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def preview(images, labels, path, difficulty, color_mode="none"):
    """Save a labelled 4x6 grid of random samples."""
    rng = np.random.default_rng(0)
    picks = rng.choice(len(images), size=24, replace=False)
    gray = images.ndim == 3  # (N, H, W) -> grayscale; (N, H, W, 3) -> colour

    fig, axes = plt.subplots(4, 6, figsize=(9, 6.5))
    for ax, i in zip(axes.flat, picks):
        ax.imshow(images[i], **({"cmap": "gray", "vmin": 0, "vmax": 255} if gray else {}))
        ax.set_title(CLASSES[labels[i]], fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Synthetic shapes — difficulty: {difficulty}, colour: {color_mode}")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"Preview saved to {path.resolve()}")
    return fig


def _cnn_accuracy(train, val, epochs=6):
    """Val accuracy of a small CNN — the baseline that respects translation."""
    import torch
    from torch import nn

    (xtr, ytr), (xva, yva) = train, val
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    channels = 3 if xtr.ndim == 4 else 1

    def to_x(a):
        t = torch.tensor(a, dtype=torch.float32, device=dev) / 255.0
        return t.permute(0, 3, 1, 2) if channels == 3 else t.unsqueeze(1)

    xtr, xva = to_x(xtr), to_x(xva)
    ytr = torch.tensor(ytr, dtype=torch.long, device=dev)
    yva = torch.tensor(yva, dtype=torch.long, device=dev)

    net = nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(64, len(CLASSES)),
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), 128):
            batch = perm[i : i + 128]
            opt.zero_grad()
            nn.functional.cross_entropy(net(xtr[batch]), ytr[batch]).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        return (net(xva).argmax(1) == yva).float().mean().item()


def sanity_check(train, val):
    """Are the classes actually separable?

    Two baselines, because they answer different questions. Raw-pixel k-means and
    logistic regression are translation-*sensitive*: with position, scale and
    rotation randomized they largely measure where the shape sits, not what it is,
    so they score poorly even when the classes are visually obvious. The small CNN
    is the honest read on "are these classes easy to tell apart".
    """
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression

    (xtr, ytr), (xva, yva) = train, val
    flat_tr = xtr.reshape(len(xtr), -1) / 255.0
    flat_va = xva.reshape(len(xva), -1) / 255.0

    clusters = KMeans(n_clusters=len(CLASSES), n_init=10, random_state=0).fit_predict(flat_tr)
    purity = sum(
        np.bincount(ytr[clusters == k]).max() for k in range(len(CLASSES)) if (clusters == k).any()
    ) / len(ytr)
    linear = LogisticRegression(max_iter=2000).fit(flat_tr, ytr).score(flat_va, yva)
    cnn = _cnn_accuracy(train, val)

    print("\nsanity check:")
    print(f"  k-means purity, raw pixels (train):      {purity:.3f}   <- translation-sensitive")
    print(f"  logistic regression, raw pixels (val):   {linear:.3f}   <- translation-sensitive")
    print(f"  small CNN (val):                         {cnn:.3f}   <- the real separability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=2000,
        help="train images per class (validation gets n/5). 2000 -> 12k train, 2.4k val",
    )
    parser.add_argument("--difficulty", default="mixed", choices=list(DIFFICULTY))
    parser.add_argument(
        "--color",
        default="none",
        choices=["none", "per-class", "random"],
        help="none: grayscale. per-class: one fixed hue per shape (colour leaks the "
        "label — a model can classify on RGB alone). random: hue independent of the "
        "class, so it is just another generative factor.",
    )
    parser.add_argument(
        "--color-jitter",
        type=float,
        default=0.0,
        help="stddev of hue noise around the per-class hue (0-1). ~0.05 keeps colour "
        "informative but stops it being a perfect giveaway. Ignored if --color random.",
    )
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/shapes"))
    parser.add_argument("--force", action="store_true", help="re-export JPEGs even if present")
    parser.add_argument("--sanity", action="store_true", help="run k-means + linear separability check")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    splits = {"train": args.n_per_class, "validation": max(1, args.n_per_class // 5)}

    data = {}
    for offset, (split, n) in enumerate(splits.items()):
        images, labels, records = generate_split(
            split,
            n,
            args.difficulty,
            args.size,
            seed=args.seed + 1000 * offset,
            color_mode=args.color,
            jitter=args.color_jitter,
        )
        write_split(args.out, split, images, labels, records, args.force)
        data[split] = (images, labels)

    print(f"\nwrote {args.out.resolve()}  (difficulty: {args.difficulty}, colour: {args.color})")

    if not args.no_preview:
        images, labels = data["train"]
        preview(
            images,
            labels,
            args.out.parent / f"{args.out.name}_preview.png",
            args.difficulty,
            args.color,
        )
        plt.show()

    if args.sanity:
        sanity_check(data["train"], data["validation"])


if __name__ == "__main__":
    main()
