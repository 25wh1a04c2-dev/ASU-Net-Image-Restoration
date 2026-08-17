
# Paste the complete code above here
"""
evaluate.py — standalone inference/evaluation script for ASU-Net.

Basic usage:
    python evaluate.py \
        --input_dir path/to/test_images \
        --output_dir path/to/restored

Optional:
    --checkpoint path/to/best_joint_asunet.pth
    --save_png
    --fp16
    --visuals

Optional metrics when matching ground truth is available:
    --gt_dir path/to/ground_truth
    --metrics
    --comparisons

Examples
--------

Normal submission:
    python evaluate.py \
        --input_dir path/to/test_images \
        --output_dir path/to/restored

Your Kaggle test:
    python evaluate.py \
        --input_dir "/kaggle/input/datasets/ajithag/kla-image-degradation/Test_NoisyLR (1)/NoisyLR" \
        --output_dir "/kaggle/working/KLA_ASUNet_satisfied/final_evaluation_outputs" \
        --save_png \
        --visuals

With ground truth:
    python evaluate.py \
        --input_dir path/to/test_images \
        --output_dir path/to/results \
        --gt_dir path/to/ground_truth \
        --save_png \
        --metrics \
        --comparisons

Outputs:
    restored .npy files
    restored .png files
    timing information

With --visuals:
    exactly 5:
        DEGRADED -> RESTORED

With --metrics and --gt_dir:
    metrics.csv
    metrics_summary.txt
    PSNR
    SSIM
    LPIPS

With --comparisons and --gt_dir:
    visual comparisons:
        DEGRADED -> RESTORED -> GROUND TRUTH
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

from model import build_model


# ============================================================
# LOAD GRAYSCALE IMAGE
# ============================================================

def _load_gray(path):
    """
    Load image as 2D float32 grayscale array.

    NPY:
        loaded directly

    PNG/TIFF/JPG:
        converted to grayscale and normalized to [0,1]
    """

    if path.lower().endswith(".npy"):

        arr = np.load(path)

        arr = np.asarray(
            arr,
            dtype=np.float32
        ).squeeze()

    else:

        from PIL import Image

        img = Image.open(path)

        if img.mode in ("I", "I;16", "I;16B"):

            arr = (
                np.asarray(
                    img.convert("I;16"),
                    dtype=np.float32
                )
                / 65535.0
            )

        else:

            arr = (
                np.asarray(
                    img.convert("L"),
                    dtype=np.float32
                )
                / 255.0
            )

    if arr.ndim != 2:

        raise ValueError(
            f"Expected 2D grayscale array after squeeze, "
            f"got shape {arr.shape} for {path}"
        )

    if not np.isfinite(arr).all():

        raise ValueError(
            f"Non-finite values found in {path}"
        )

    return arr


# ============================================================
# SAVE PNG
# ============================================================

def _save_png(arr, path):

    from PIL import Image

    arr = np.asarray(
        arr,
        dtype=np.float32
    )

    arr = np.clip(
        arr,
        0.0,
        1.0
    )

    png = np.round(
        arr * 255.0
    ).astype(np.uint8)

    # No deprecated Pillow mode argument.
    Image.fromarray(png).save(path)


# ============================================================
# FIND INPUT FILES
# ============================================================

def _find_images(input_dir):

    extensions = (
        "*.npy",
        "*.png",
        "*.tif",
        "*.tiff",
        "*.jpg",
        "*.jpeg"
    )

    files = []

    for ext in extensions:

        files.extend(
            glob.glob(
                os.path.join(
                    input_dir,
                    ext
                )
            )
        )

    return sorted(files)


# ============================================================
# AUTOMATIC CHECKPOINT
# ============================================================

def _default_checkpoint():

    script_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    candidates = [
        os.path.join(
            script_dir,
            "best_joint_asunet.pth"
        ),
        os.path.join(
            script_dir,
            "best_joint_asunet.pt"
        )
    ]

    for path in candidates:

        if os.path.exists(path):

            return path

    return candidates[0]


# ============================================================
# PSNR
# ============================================================

def _psnr(pred, gt):

    pred = np.asarray(
        pred,
        dtype=np.float32
    )

    gt = np.asarray(
        gt,
        dtype=np.float32
    )

    mse = np.mean(
        (pred - gt) ** 2,
        dtype=np.float64
    )

    if mse == 0:

        return float("inf")

    return float(
        10.0 * np.log10(
            1.0 / mse
        )
    )


# ============================================================
# SSIM
# ============================================================

def _ssim(pred, gt):

    try:

        from skimage.metrics import structural_similarity

    except ImportError:

        raise ImportError(
            "SSIM requires scikit-image.\n"
            "Install with:\n"
            "pip install scikit-image"
        )

    pred = np.asarray(
        pred,
        dtype=np.float32
    )

    gt = np.asarray(
        gt,
        dtype=np.float32
    )

    min_dim = min(
        pred.shape
    )

    if min_dim >= 7:

        win_size = 7

    else:

        win_size = (
            min_dim
            if min_dim % 2 == 1
            else min_dim - 1
        )

        if win_size < 3:

            raise ValueError(
                f"Images too small for SSIM: "
                f"{pred.shape}"
            )

    return float(
        structural_similarity(
            gt,
            pred,
            data_range=1.0,
            win_size=win_size
        )
    )


# ============================================================
# LPIPS
# ============================================================

def _lpips_score(
    pred,
    gt,
    lpips_model,
    device
):

    pred = np.asarray(
        pred,
        dtype=np.float32
    )

    gt = np.asarray(
        gt,
        dtype=np.float32
    )

    pred_t = (
        torch.from_numpy(pred)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    gt_t = (
        torch.from_numpy(gt)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # LPIPS expects 3-channel images.
    pred_t = pred_t.repeat(
        1, 3, 1, 1
    )

    gt_t = gt_t.repeat(
        1, 3, 1, 1
    )

    # [0,1] -> [-1,1]
    pred_t = pred_t * 2.0 - 1.0
    gt_t = gt_t * 2.0 - 1.0

    pred_t = pred_t.to(device)
    gt_t = gt_t.to(device)

    with torch.no_grad():

        value = lpips_model(
            pred_t,
            gt_t
        )

    return float(
        value.detach()
        .cpu()
        .item()
    )


# ============================================================
# DEGRADED -> RESTORED VISUAL
# ============================================================

def _save_degraded_restored(
    degraded,
    restored,
    output_path
):
    """
    Save:

        DEGRADED INPUT | RESTORED OUTPUT
    """

    from PIL import Image, ImageDraw

    degraded = np.clip(
        degraded,
        0.0,
        1.0
    )

    restored = np.clip(
        restored,
        0.0,
        1.0
    )

    d = np.round(
        degraded * 255.0
    ).astype(np.uint8)

    r = np.round(
        restored * 255.0
    ).astype(np.uint8)

    d_img = Image.fromarray(d)
    r_img = Image.fromarray(r)

    # Display both at the same height.
    target_h = max(
        d_img.height,
        r_img.height
    )

    def resize_keep_ratio(img, h):

        if img.height == h:

            return img

        new_w = int(
            img.width * h / img.height
        )

        return img.resize(
            (new_w, h),
            Image.Resampling.BILINEAR
        )

    d_img = resize_keep_ratio(
        d_img,
        target_h
    )

    r_img = resize_keep_ratio(
        r_img,
        target_h
    )

    label_h = 40

    canvas = Image.new(
        "L",
        (
            d_img.width + r_img.width,
            target_h + label_h
        ),
        255
    )

    canvas.paste(
        d_img,
        (0, label_h)
    )

    canvas.paste(
        r_img,
        (
            d_img.width,
            label_h
        )
    )

    draw = ImageDraw.Draw(
        canvas
    )

    # Labels
    draw.text(
        (
            max(
                5,
                d_img.width // 2 - 40
            ),
            12
        ),
        "DEGRADED",
        fill=0
    )

    draw.text(
        (
            d_img.width
            + max(
                5,
                r_img.width // 2 - 40
            ),
            12
        ),
        "RESTORED",
        fill=0
    )

    canvas.save(
        output_path
    )


# ============================================================
# DEGRADED -> RESTORED -> GT VISUAL
# ============================================================

def _save_three_way_comparison(
    degraded,
    restored,
    gt,
    output_path
):
    """
    Save:

        DEGRADED | RESTORED | GROUND TRUTH
    """

    from PIL import Image, ImageDraw

    degraded = np.clip(
        degraded,
        0.0,
        1.0
    )

    restored = np.clip(
        restored,
        0.0,
        1.0
    )

    gt = np.clip(
        gt,
        0.0,
        1.0
    )

    d_img = Image.fromarray(
        np.round(
            degraded * 255.0
        ).astype(np.uint8)
    )

    r_img = Image.fromarray(
        np.round(
            restored * 255.0
        ).astype(np.uint8)
    )

    g_img = Image.fromarray(
        np.round(
            gt * 255.0
        ).astype(np.uint8)
    )

    target_h = max(
        d_img.height,
        r_img.height,
        g_img.height
    )

    def resize_keep_ratio(img, h):

        if img.height == h:

            return img

        new_w = int(
            img.width * h / img.height
        )

        return img.resize(
            (new_w, h),
            Image.Resampling.BILINEAR
        )

    d_img = resize_keep_ratio(
        d_img,
        target_h
    )

    r_img = resize_keep_ratio(
        r_img,
        target_h
    )

    g_img = resize_keep_ratio(
        g_img,
        target_h
    )

    label_h = 40

    canvas = Image.new(
        "L",
        (
            d_img.width
            + r_img.width
            + g_img.width,
            target_h + label_h
        ),
        255
    )

    x = 0

    canvas.paste(
        d_img,
        (x, label_h)
    )

    x += d_img.width

    canvas.paste(
        r_img,
        (x, label_h)
    )

    x += r_img.width

    canvas.paste(
        g_img,
        (x, label_h)
    )

    draw = ImageDraw.Draw(
        canvas
    )

    labels = [
        ("DEGRADED", d_img.width),
        ("RESTORED", r_img.width),
        ("GROUND TRUTH", g_img.width)
    ]

    x = 0

    for label, width in labels:

        bbox = draw.textbbox(
            (0, 0),
            label
        )

        text_w = (
            bbox[2] - bbox[0]
        )

        tx = x + max(
            5,
            (width - text_w) // 2
        )

        draw.text(
            (tx, 12),
            label,
            fill=0
        )

        x += width

    canvas.save(
        output_path
    )


# ============================================================
# FIND GROUND TRUTH
# ============================================================

def _find_gt(
    gt_dir,
    input_path
):

    basename = os.path.basename(
        input_path
    )

    stem = os.path.splitext(
        basename
    )[0]

    # First: exact filename
    candidates = [
        os.path.join(
            gt_dir,
            basename
        ),

        # Then .npy using same stem
        os.path.join(
            gt_dir,
            stem + ".npy"
        ),

        # Then common image extensions
        os.path.join(
            gt_dir,
            stem + ".png"
        ),

        os.path.join(
            gt_dir,
            stem + ".tif"
        ),

        os.path.join(
            gt_dir,
            stem + ".tiff"
        )
    ]

    for path in candidates:

        if os.path.exists(path):

            return path

    return None


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Standalone ASU-Net inference and optional evaluation."
        )
    )

    # Required submission arguments
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing degraded test images."
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory for restored outputs."
    )

    # Checkpoint
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint path. If omitted, automatically "
            "searches next to evaluate.py."
        )
    )

    # Output options
    parser.add_argument(
        "--save_png",
        action="store_true",
        help="Also save 8-bit PNG previews."
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 inference on CUDA."
    )

    # Visual evidence
    parser.add_argument(
        "--visuals",
        action="store_true",
        help=(
            "Save exactly 5 representative "
            "DEGRADED -> RESTORED comparisons."
        )
    )

    # Ground truth / metrics
    parser.add_argument(
        "--gt_dir",
        default=None,
        help=(
            "Optional directory containing matching "
            "ground-truth images."
        )
    )

    parser.add_argument(
        "--metrics",
        action="store_true",
        help=(
            "Calculate PSNR, SSIM and LPIPS. "
            "Requires --gt_dir."
        )
    )

    parser.add_argument(
        "--comparisons",
        action="store_true",
        help=(
            "Save DEGRADED -> RESTORED -> GROUND TRUTH "
            "comparisons. Requires --gt_dir."
        )
    )

    args = parser.parse_args()

    # ========================================================
    # VALIDATION
    # ========================================================

    if not os.path.isdir(
        args.input_dir
    ):

        print(
            f"ERROR: input_dir not found: "
            f"{args.input_dir}",
            file=sys.stderr
        )

        sys.exit(1)

    if (
        args.metrics
        or args.comparisons
    ) and not args.gt_dir:

        print(
            "ERROR: --metrics and --comparisons "
            "require --gt_dir.",
            file=sys.stderr
        )

        sys.exit(1)

    if args.gt_dir:

        if not os.path.isdir(
            args.gt_dir
        ):

            print(
                f"ERROR: gt_dir not found: "
                f"{args.gt_dir}",
                file=sys.stderr
            )

            sys.exit(1)

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    visual_dir = None

    if args.visuals:

        visual_dir = os.path.join(
            args.output_dir,
            "visual_comparisons"
        )

        os.makedirs(
            visual_dir,
            exist_ok=True
        )

    comparison_dir = None

    if args.comparisons:

        comparison_dir = os.path.join(
            args.output_dir,
            "gt_comparisons"
        )

        os.makedirs(
            comparison_dir,
            exist_ok=True
        )

    # ========================================================
    # CHECKPOINT
    # ========================================================

    checkpoint = (
        args.checkpoint
        if args.checkpoint is not None
        else _default_checkpoint()
    )

    if not os.path.exists(
        checkpoint
    ):

        print(
            "ERROR: checkpoint not found:\n"
            f"{checkpoint}\n\n"
            "Place best_joint_asunet.pth beside "
            "evaluate.py or provide --checkpoint.",
            file=sys.stderr
        )

        sys.exit(1)

    # ========================================================
    # DEVICE
    # ========================================================

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("ASU-NET EVALUATION")
    print("=" * 70)

    print(
        f"Device: {device}"
    )

    print(
        f"Checkpoint: {checkpoint}"
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    try:

        ckpt = torch.load(
            checkpoint,
            map_location=device,
            weights_only=False
        )

        cfg = ckpt.get(
            "config",
            {}
        )

        model = build_model(
            base=cfg.get(
                "base",
                32
            ),
            blocks=cfg.get(
                "blocks",
                3
            ),
            bottleneck=cfg.get(
                "bottleneck",
                4
            )
        ).to(device)

        model.load_state_dict(
            ckpt["model"]
        )

        model.eval()

        if (
            args.fp16
            and device == "cuda"
        ):

            model.half()

    except Exception as e:

        print(
            f"ERROR: failed to load checkpoint "
            f"'{checkpoint}': {e}",
            file=sys.stderr
        )

        sys.exit(1)

    print(
        f"Loaded checkpoint: "
        f"epoch={ckpt.get('epoch', '?')}  "
        f"best_psnr="
        f"{ckpt.get('best_psnr', float('nan')):.3f}dB  "
        f"best_ssim="
        f"{ckpt.get('best_ssim', float('nan')):.4f}"
    )

    # ========================================================
    # FIND INPUT FILES
    # ========================================================

    files = _find_images(
        args.input_dir
    )

    if not files:

        print(
            f"ERROR: no images found in "
            f"{args.input_dir}",
            file=sys.stderr
        )

        sys.exit(1)

    print(
        f"Found {len(files)} images."
    )

    # ========================================================
    # SELECT EXACTLY 5 VISUAL INDICES
    # ========================================================

    visual_indices = set()

    if args.visuals:

        # For 400 images this gives:
        # 0, 100, 200, 300, 399
        #
        # For any other dataset size, np.linspace
        # still selects exactly 5 positions.

        selected = np.linspace(
            0,
            len(files) - 1,
            5,
            dtype=int
        )

        visual_indices = set(
            selected.tolist()
        )

        print(
            "Visual samples:"
        )

        for idx in selected:

            print(
                f"  {idx}: "
                f"{os.path.basename(files[idx])}"
            )

    # ========================================================
    # OPTIONAL LPIPS
    # ========================================================

    lpips_model = None

    if args.metrics:

        try:

            import lpips

        except ImportError:

            print(
                "\nERROR: LPIPS package is not installed.\n"
                "Install it using:\n"
                "pip install lpips",
                file=sys.stderr
            )

            sys.exit(1)

        print(
            "Loading LPIPS..."
        )

        lpips_model = lpips.LPIPS(
            net="alex"
        ).to(device)

        lpips_model.eval()

    # ========================================================
    # METRIC STORAGE
    # ========================================================

    psnr_values = []
    ssim_values = []
    lpips_values = []

    metric_names = []

    times = []

    n_failed = 0
    n_ok = 0

    # ========================================================
    # INFERENCE
    # ========================================================

    print(
        "\nRestoring..."
    )

    with torch.no_grad():

        for index, f in enumerate(files):

            try:

                # ------------------------------------------------
                # LOAD INPUT
                # ------------------------------------------------

                arr = _load_gray(
                    f
                )

                x = (
                    torch.from_numpy(arr)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )

                if (
                    args.fp16
                    and device == "cuda"
                ):

                    x = x.half()

                # ------------------------------------------------
                # TIMING
                # ------------------------------------------------

                if device == "cuda":

                    torch.cuda.synchronize()

                t0 = time.time()

                # ------------------------------------------------
                # ONE JOINT MODEL FORWARD PASS
                # ------------------------------------------------

                pred = model(
                    x,
                    scale=2
                )

                if device == "cuda":

                    torch.cuda.synchronize()

                dt = (
                    time.time()
                    - t0
                )

                times.append(
                    dt
                )

                # ------------------------------------------------
                # OUTPUT
                # ------------------------------------------------

                pred = (
                    pred
                    .float()
                    .clamp(
                        0.0,
                        1.0
                    )
                    [0, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                stem = os.path.splitext(
                    os.path.basename(f)
                )[0]

                # ------------------------------------------------
                # SAVE NUMPY OUTPUT
                # ------------------------------------------------

                np.save(
                    os.path.join(
                        args.output_dir,
                        f"{stem}_restored.npy"
                    ),
                    pred
                )

                # ------------------------------------------------
                # SAVE PNG OUTPUT
                # ------------------------------------------------

                if args.save_png:

                    _save_png(
                        pred,
                        os.path.join(
                            args.output_dir,
                            f"{stem}_restored.png"
                        )
                    )

                # ------------------------------------------------
                # FIVE VISUAL COMPARISONS
                # ------------------------------------------------

                if (
                    args.visuals
                    and index in visual_indices
                ):

                    visual_path = os.path.join(
                        visual_dir,
                        f"{stem}_comparison.png"
                    )

                    _save_degraded_restored(
                        arr,
                        pred,
                        visual_path
                    )

                # ------------------------------------------------
                # GROUND TRUTH
                # ------------------------------------------------

                if args.gt_dir:

                    gt_path = _find_gt(
                        args.gt_dir,
                        f
                    )

                    if gt_path is None:

                        print(
                            f"WARNING: GT not found for "
                            f"{os.path.basename(f)}"
                        )

                    else:

                        gt = _load_gray(
                            gt_path
                        )

                        # Prediction must match GT.
                        if pred.shape != gt.shape:

                            raise ValueError(
                                "Prediction/GT shape mismatch: "
                                f"pred={pred.shape}, "
                                f"gt={gt.shape}"
                            )

                        # ------------------------------------------------
                        # METRICS
                        # ------------------------------------------------

                        if args.metrics:

                            psnr_value = _psnr(
                                pred,
                                gt
                            )

                            ssim_value = _ssim(
                                pred,
                                gt
                            )

                            lpips_value = _lpips_score(
                                pred,
                                gt,
                                lpips_model,
                                device
                            )

                            psnr_values.append(
                                psnr_value
                            )

                            ssim_values.append(
                                ssim_value
                            )

                            lpips_values.append(
                                lpips_value
                            )

                            metric_names.append(
                                stem
                            )

                        # ------------------------------------------------
                        # FIVE GT COMPARISONS
                        # ------------------------------------------------

                        if (
                            args.comparisons
                            and index in visual_indices
                        ):

                            comparison_path = os.path.join(
                                comparison_dir,
                                f"{stem}_comparison.png"
                            )

                            _save_three_way_comparison(
                                arr,
                                pred,
                                gt,
                                comparison_path
                            )

                n_ok += 1

                # ------------------------------------------------
                # PROGRESS
                # ------------------------------------------------

                if (
                    (index + 1) % 25 == 0
                    or index == 0
                    or index == len(files) - 1
                ):

                    print(
                        f"[{index + 1}/{len(files)}] "
                        f"{os.path.basename(f)} "
                        f"{dt * 1000:.1f} ms"
                    )

            except Exception as e:

                print(
                    f"WARNING: failed on {f}: {e}",
                    file=sys.stderr
                )

                n_failed += 1

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        f"Done. {n_ok}/{len(files)} images restored "
        f"-> {args.output_dir}"
    )

    if n_failed:

        print(
            f"WARNING: {n_failed} file(s) failed "
            f"and were skipped."
        )

    # ========================================================
    # TIMING
    # ========================================================

    if times:

        print(
            f"Timing: "
            f"avg={np.mean(times) * 1000:.1f}ms  "
            f"max={np.max(times) * 1000:.1f}ms  "
            f"(device={device}, fp16={args.fp16})"
        )

    # ========================================================
    # METRICS SUMMARY
    # ========================================================

    if args.metrics:

        if psnr_values:

            mean_psnr = float(
                np.mean(
                    psnr_values
                )
            )

            mean_ssim = float(
                np.mean(
                    ssim_values
                )
            )

            mean_lpips = float(
                np.mean(
                    lpips_values
                )
            )

            print(
                "\nTEST-SET METRICS"
            )

            print(
                f"PSNR  : {mean_psnr:.4f} dB"
            )

            print(
                f"SSIM  : {mean_ssim:.6f}"
            )

            print(
                f"LPIPS : {mean_lpips:.6f}"
            )

            # ------------------------------------------------
            # SUMMARY FILE
            # ------------------------------------------------

            summary_path = os.path.join(
                args.output_dir,
                "metrics_summary.txt"
            )

            with open(
                summary_path,
                "w",
                encoding="utf-8"
            ) as out:

                out.write(
                    "ASU-Net Test-Set Metrics\n"
                )

                out.write(
                    "========================\n"
                )

                out.write(
                    f"Images evaluated: "
                    f"{len(psnr_values)}\n"
                )

                out.write(
                    f"PSNR: "
                    f"{mean_psnr:.6f} dB\n"
                )

                out.write(
                    f"SSIM: "
                    f"{mean_ssim:.6f}\n"
                )

                out.write(
                    f"LPIPS: "
                    f"{mean_lpips:.6f}\n"
                )

            # ------------------------------------------------
            # CSV
            # ------------------------------------------------

            csv_path = os.path.join(
                args.output_dir,
                "metrics.csv"
            )

            with open(
                csv_path,
                "w",
                encoding="utf-8"
            ) as out:

                out.write(
                    "filename,psnr_db,ssim,lpips\n"
                )

                for i in range(
                    len(psnr_values)
                ):

                    out.write(
                        f"{metric_names[i]},"
                        f"{psnr_values[i]:.6f},"
                        f"{ssim_values[i]:.6f},"
                        f"{lpips_values[i]:.6f}\n"
                    )

            print(
                "\nMetrics saved:"
            )

            print(
                f"  {summary_path}"
            )

            print(
                f"  {csv_path}"
            )

        else:

            print(
                "\nNo valid GT pairs found."
            )

    # ========================================================
    # VISUAL SUMMARY
    # ========================================================

    if args.visuals:

        print(
            "\nVisual evidence:"
        )

        print(
            "  Exactly 5 "
            "DEGRADED -> RESTORED images saved."
        )

        print(
            f"  Directory: {visual_dir}"
        )

    if args.comparisons:

        print(
            "\nGT comparisons:"
        )

        print(
            "  Up to 5 "
            "DEGRADED -> RESTORED -> GROUND TRUTH "
            "images saved."
        )

        print(
            f"  Directory: {comparison_dir}"
        )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()
