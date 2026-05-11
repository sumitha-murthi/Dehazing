import cv2
import matplotlib
import numpy as np
import os
import re
import torch
import time
from urllib.parse import urlparse

from depth_anything_v2.dpt import DepthAnythingV2

# ===================== USER SETTINGS =====================
# Set to None to ask user each run.
IMAGE_PATH = None
# Optional: set to None for auto-detection.
# You can also set env var DEPTH_ANYTHING_CHECKPOINT.
CHECKPOINT_PATH = None
ENCODER = "vitl"           # vits | vitb | vitl | vitg
INPUT_SIZE = 518
OUTPUT_DIR = "output"
# ========================================================

# Auto-download source for missing checkpoint files.
CHECKPOINT_URLS = {
    "vitl": "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth",
}


def estimate_airlight(image, depth, top_percent=0.001):
    # Airlight is estimated from farthest pixels because haze effect is strongest there.
    # Using the top depth percentile makes this robust to local bright objects.
    flat_I = image.reshape(-1, 3)
    flat_d = depth.reshape(-1)

    k = max(1, int(len(flat_d) * top_percent))
    idx = np.argsort(flat_d)[-k:]

    return np.mean(flat_I[idx], axis=0)


def resolve_checkpoint_path(encoder, checkpoint_path=None):
    # Build multiple candidate paths so the project remains portable after zip/share.
    # We prefer configuration override first, then env var, then local defaults.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_name = f"depth_anything_v2_{encoder}.pth"
    candidates = []

    def add_candidate(path):
        if not path:
            return
        candidates.append(path)
        if not os.path.isabs(path):
            candidates.append(os.path.join(script_dir, path))
            candidates.append(os.path.abspath(path))

    # 1) Explicit path from settings
    add_candidate(checkpoint_path)

    # 2) Optional environment override
    add_candidate(os.getenv("DEPTH_ANYTHING_CHECKPOINT"))

    # 3) Common portable locations
    add_candidate(os.path.join("checkpoints", checkpoint_name))
    add_candidate(checkpoint_name)

    # Remove duplicates while preserving order, so search order remains predictable.
    seen = set()
    unique_candidates = []
    for path in candidates:
        norm_path = os.path.normpath(path)
        if norm_path not in seen:
            seen.add(norm_path)
            unique_candidates.append(norm_path)

    for path in unique_candidates:
        if os.path.isfile(path):
            return path

    # If not found locally, try auto-download for the selected encoder.
    downloaded = download_checkpoint_if_missing(script_dir, encoder, checkpoint_name)
    if downloaded:
        return downloaded

    searched = "\n".join(f" - {p}" for p in unique_candidates)
    raise FileNotFoundError(
        f"Checkpoint not found for encoder '{encoder}'.\n"
        f"Searched:\n{searched}\n"
        f"Also tried auto-download and failed.\n"
        f"Place the file under 'checkpoints/{checkpoint_name}' or set DEPTH_ANYTHING_CHECKPOINT."
    )


def download_checkpoint_if_missing(script_dir, encoder, checkpoint_name):
    url = CHECKPOINT_URLS.get(encoder)
    if not url:
        print(f"No auto-download URL configured for encoder '{encoder}'.")
        return None

    parsed = urlparse(url)
    if not parsed.scheme.startswith("http"):
        print("Invalid checkpoint URL. Skipping auto-download.")
        return None

    checkpoints_dir = os.path.join(script_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    target_path = os.path.join(checkpoints_dir, checkpoint_name)

    if os.path.isfile(target_path):
        return target_path

    print(f"Checkpoint not found locally. Downloading from: {url}")
    try:
        # torch.hub downloader avoids adding new dependency like requests.
        torch.hub.download_url_to_file(url, target_path, progress=True)
    except Exception as e:
        print(f"Checkpoint download failed: {e}")
        return None

    if os.path.isfile(target_path):
        print(f"Checkpoint downloaded to: {target_path}")
        return target_path

    print("Checkpoint download did not create expected file.")
    return None


def resolve_image_path(image_path=None):
    def sanitize_path(raw_path):
        cleaned = (raw_path or "").strip()
        if not cleaned:
            return cleaned

        # Support accidental PowerShell command-style paste: & 'C:\path\file.jpg'
        cleaned = re.sub(r"^\s*&\s*", "", cleaned)

        # Remove one matching pair of surrounding quotes.
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()

        # Support drag-and-drop file URI format.
        if cleaned.lower().startswith("file://"):
            parsed = urlparse(cleaned)
            cleaned = parsed.path
            if os.name == "nt" and cleaned.startswith("/"):
                cleaned = cleaned[1:]

        return os.path.normpath(cleaned)

    # Keep both workflows:
    # - preset path for automation
    # - interactive prompt for shared/manual use
    normalized_image_path = sanitize_path(image_path)
    if normalized_image_path and os.path.isfile(normalized_image_path):
        return normalized_image_path

    entered = sanitize_path(input("Enter image path (or drag and drop image here): "))
    if not entered:
        raise ValueError("No image path provided.")
    if not os.path.isfile(entered):
        raise FileNotFoundError(f"Image not found: {entered}")
    return entered


def main():

    # ---------------- DEVICE ----------------
    # Runtime device auto-selection improves compatibility across machines.
    DEVICE = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"🖥️ Running on device: {DEVICE}")

    # ---------------- MODEL CONFIG ----------------
    # Each encoder variant has different width/channel settings in Depth Anything V2.
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }
    resolved_checkpoint = resolve_checkpoint_path(ENCODER, CHECKPOINT_PATH)
    resolved_image_path = resolve_image_path(IMAGE_PATH)
    print(f"Using checkpoint: {resolved_checkpoint}")
    print(f"Using image: {resolved_image_path}")

    # ---------------- LOAD MAIN MODEL ----------------
    # map_location='cpu' avoids CUDA load issues when checkpoint is opened on CPU-only systems.
    model = DepthAnythingV2(**model_configs[ENCODER])
    model.load_state_dict(torch.load(resolved_checkpoint, map_location="cpu"))
    model = model.to(DEVICE).eval()

    # ---------------- PARAMETERS ----------------
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🔢 Total Parameters: {total_params/1e6:.2f} Million")

    # ---------------- GFLOPs (SAFE: SEPARATE MODEL) ----------------
    try:
        from thop import profile

        # Use a separate instance so profiling does not interfere with inference state/memory.
        flops_model = DepthAnythingV2(**model_configs[ENCODER])
        flops_model.load_state_dict(torch.load(resolved_checkpoint, map_location="cpu"))
        flops_model.eval()

        dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        flops, _ = profile(flops_model, inputs=(dummy,), verbose=False)

        print(f"⚙️ GFLOPs: {flops/1e9:.2f}")

        del flops_model  # 🔥 IMPORTANT

    except Exception as e:
        print("⚠️ FLOPs computation skipped")
        print(e)

    # ---------------- READ IMAGE ----------------
    raw_image = cv2.imread(resolved_image_path)
    assert raw_image is not None, "❌ Failed to load image"

    # ---------------- DEPTH INFERENCE (TIME + VRAM) ----------------
    if DEVICE == "cuda":
        # Reset before inference so reported VRAM is only for this image run.
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        depth = model.infer_image(raw_image, INPUT_SIZE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    end = time.time()

    print(f"⏱️ Inference Time: {(end - start) * 1000:.2f} ms")

    if DEVICE == "cuda":
        vram = torch.cuda.max_memory_allocated() / 1024**2
        print(f"🧠 Peak VRAM Usage: {vram:.2f} MB")

    # ---------------- DEPTH NORMALIZATION ----------------
    # Normalize depth to [0,1] so dehazing parameters are scene-independent.
    # Lower clamp prevents extreme amplification in near-zero transmission zones.
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    depth = np.clip(depth.astype(np.float32), 0.08, 1.0)

    # ---------------- SAVE DEPTH MAPS ----------------
    # Saving both raw and visualized depth helps debugging/tuning later.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(os.path.join(OUTPUT_DIR, "depth_raw.npy"), depth)

    depth_gray = (depth * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "depth_gray.png"), depth_gray)

    cmap = matplotlib.colormaps.get_cmap("Spectral_r")
    depth_color = (cmap(depth)[:, :, :3] * 255).astype(np.uint8)
    depth_color = depth_color[:, :, ::-1]
    cv2.imwrite(os.path.join(OUTPUT_DIR, "depth_color.png"), depth_color)

    # ---------------- AIRLIGHT ----------------
    # Convert to float before atmospheric scattering math to avoid uint8 overflow.
    I_float = raw_image.astype(np.float32)
    A = estimate_airlight(I_float, depth)
    # Slight scaling and clipping stabilize color cast across different scenes.
    A = np.clip(A * 1.03, 190, 245).reshape(1, 1, 3)
    print(f"🌫 Estimated Airlight: {A.flatten()}")

    # ---------------- DEHAZING ----------------
    # Depth-adaptive beta approximates stronger haze in distant regions.
    beta_min, beta_max = 0.3, 0.6
    beta_map = beta_min + (beta_max - beta_min) * (depth ** 1.2)

    # Transmission from atmospheric scattering model: t(x)=exp(-beta*d).
    transmission = np.exp(-beta_map * depth)
    # Floor at 0.35 to avoid unstable division and noisy over-enhancement.
    transmission = np.clip(transmission, 0.35, 1.0)

    t_3c = np.repeat(transmission[:, :, None], 3, axis=2) + 1e-6
    # Recover scene radiance J from haze model I = J*t + A*(1-t).
    J = (I_float - A * (1 - t_3c)) / t_3c
    J = np.clip(J, 0, 255).astype(np.uint8)

    # ---------------- GAMMA ----------------
    # Mild gamma keeps result natural after dehazing (prevents flat contrast look).
    J = np.power(J.astype(np.float32) / 255.0, 0.95)
    J = np.clip(J * 255, 0, 255).astype(np.uint8)

    # ---------------- CLAHE ----------------
    # CLAHE on L channel boosts local contrast while preserving color fidelity.
    lab = cv2.cvtColor(J, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l = clahe.apply(l)

    dehazed = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # ---------------- SATURATION ----------------
    # Slightly reduce saturation to avoid over-vivid colors after contrast enhancement.
    hsv = cv2.cvtColor(dehazed, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * 0.92, 0, 255).astype(np.uint8)
    dehazed = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)

    cv2.imwrite(os.path.join(OUTPUT_DIR, "dehazed_output.png"), dehazed)

    print("✅ Dehazed image saved")
    print("✅ Depth maps saved")


if __name__ == "__main__":
    main()
