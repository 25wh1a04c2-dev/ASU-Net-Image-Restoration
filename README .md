# ASU-Net: Image Restoration for Noisy Low-Resolution Images

This repository contains the **ASU-Net** image restoration model developed for the paired image restoration task. The model receives a **single-channel degraded image** (noisy + low resolution) and reconstructs a **clean high-resolution image**.

The submission includes the trained checkpoint, model definition, training notebook, evaluation script, and sample restored outputs.

## 1. Project Overview

The task is to learn a mapping:

**Degraded Noisy Low-Resolution Image → Clean High-Resolution Image**

The degradation handled by the training pipeline combines:

- Additive Gaussian noise
- Multiplicative/signal-dependent noise
- Spatial downsampling by a factor of 2

The restoration network performs both **denoising and 2× super-resolution jointly**.

## 2. Main Components

| File / Folder | Description |
|---|---|
| `model.py` | ASU-Net architecture and model construction |
| `best_joint_asunet.pth` | Trained/best model checkpoint |
| `training.ipynb` | Complete training and evaluation notebook |
| `evaluate.py` | Standalone inference and optional evaluation script |
| `requirements.txt` | Python environment dependencies |
| `restored_test_outputs/` | Generated restored test outputs |
| `restored_test_outputs/visual_comparisons/` | Example degraded/restored visual comparisons |

## 3. ASU-Net Architecture

ASU-Net is a U-Net-style encoder-decoder designed for grayscale image restoration.

### Architecture characteristics

- Input: 1-channel grayscale image
- Output: 1-channel restored image
- Upscaling factor: **2×**
- Base feature channels: **32**
- NAF blocks per encoder/decoder stage: **3**
- Bottleneck NAF blocks: **4**
- Total trainable parameters: approximately **1.076 million**

### Major building blocks

**NAF block**
- Group normalization
- Pointwise convolution
- Depthwise convolution
- Simple gating
- Efficient Channel Attention (ECA)
- Feed-forward network
- Residual connections

**Skip-Gating (SG)**

The encoder and decoder features are combined using a learned gating mechanism before entering the decoder blocks.

**Pixel Shuffle**

Pixel Shuffle is used for learned upsampling in the decoder and final reconstruction path.

**Residual reconstruction**

The network also creates a bicubic 2× upsampled version of the input and adds the learned residual correction to it:

`Restored = Bicubic_Upsample(Input) + Network_Residual`

This gives the network a strong baseline reconstruction while allowing it to concentrate on removing degradation and recovering missing details.

## 4. Training Configuration

The supplied training notebook uses the following configuration:

| Parameter | Value |
|---|---:|
| Scale | 2 |
| Patch size | 96 × 96 (LR) |
| Batch size | 8 |
| Epochs | 60 |
| Initial learning rate | 2e-4 |
| Weight decay | 1e-4 |
| Validation ratio | 10% |
| Base channels | 32 |
| NAF blocks | 3 |
| Bottleneck blocks | 4 |
| Random seed | 42 |
| Optimizer | AdamW |
| LR scheduler | CosineAnnealingLR |
| Minimum learning rate | 1e-6 |
| Gradient clipping | 1.0 |
| Mixed precision | Enabled when CUDA is available |

## 5. Loss Function

The training objective combines three components:

1. **Charbonnier loss** – robust pixel reconstruction loss.
2. **Edge loss** – encourages preservation of image edges and structures using Sobel gradients.
3. **High-frequency/detail loss** – compares high-frequency residual components obtained using local average filtering.

The implemented objective is:

`Total Loss = Charbonnier + 0.05 × Edge Loss + 0.05 × High-Frequency L1 Loss`

## 6. Data Preparation

The training notebook expects paired grayscale `.npy` files with matching filenames/stems:

```text
train/
├── GT/
│   ├── 000000.npy
│   ├── 000001.npy
│   └── ...
└── NoisyLR/
    ├── 000000.npy
    ├── 000001.npy
    └── ...
```

For every ground-truth image, a corresponding low-resolution noisy image is generated/used.

The training degradation pipeline applies:

1. Additive Gaussian noise
2. Multiplicative noise
3. 2× spatial downsampling using area interpolation

During training, random LR patches of size up to 96×96 are selected. Horizontal and vertical flips are also used as augmentation.

## 7. Training

The complete training procedure is available in `training.ipynb`.

For a Kaggle environment, enable a GPU and run the notebook from top to bottom.

The notebook automatically:

- Loads paired GT/LR data
- Creates training and validation splits
- Trains ASU-Net
- Reports training loss, validation loss, PSNR and SSIM
- Saves the best checkpoint according to validation PSNR
- Records training history
- Generates restored test images
- Can optionally evaluate LPIPS when ground truth is available

The best checkpoint is saved as:

```text
best_joint_asunet.pth
```

## 8. Standalone Inference

Place the following files in the same directory:

```text
model.py
evaluate.py
best_joint_asunet.pth
```

Then run:

```bash
python evaluate.py \
    --input_dir path/to/test_images \
    --output_dir path/to/restored
```

The checkpoint is automatically searched for in the same directory as `evaluate.py`.

### Save PNG outputs

```bash
python evaluate.py \
    --input_dir path/to/test_images \
    --output_dir path/to/restored \
    --save_png
```

### Use a specific checkpoint

```bash
python evaluate.py \
    --input_dir path/to/test_images \
    --output_dir path/to/restored \
    --checkpoint path/to/best_joint_asunet.pth \
    --save_png
```

### Generate visual examples

```bash
python evaluate.py \
    --input_dir path/to/test_images \
    --output_dir path/to/restored \
    --save_png \
    --visuals
```

The visual mode generates up to five example visualizations showing the degraded input and restored output.

## 9. Evaluation With Ground Truth

If matching ground-truth images are available, run:

```bash
python evaluate.py \
    --input_dir path/to/test_images \
    --output_dir path/to/results \
    --gt_dir path/to/ground_truth \
    --save_png \
    --metrics \
    --comparisons
```

The evaluation can report:

- **PSNR** – pixel-level reconstruction quality
- **SSIM** – structural similarity
- **LPIPS** – perceptual similarity, when the required package/model is available

It can also generate:

```text
metrics.csv
metrics_summary.txt
visual comparisons
```

## 10. Input and Output Formats

The model works with single-channel grayscale images.

Supported input formats in `evaluate.py` include:

- `.npy`
- `.png`
- `.tif`
- `.tiff`
- `.jpg`
- `.jpeg`

For `.npy`, the array is loaded directly and must represent a valid 2-D grayscale image.

PNG/TIFF/JPG inputs are converted to grayscale and normalized to `[0, 1]`.

PNG outputs are clipped to `[0, 1]` and saved as 8-bit grayscale images.

## 11. Checkpoint Information

`best_joint_asunet.pth` stores the trained model state together with metadata such as:

- Training epoch
- Best validation PSNR
- Validation SSIM
- Scale factor
- Grayscale configuration
- Model configuration

The architecture in `model.py` must not be renamed or structurally changed when loading this checkpoint because the checkpoint state-dictionary keys depend on the module names used by the training notebook.

## 12. Reproducibility

The training notebook sets random seeds to **42** for Python, NumPy and PyTorch. CUDA seeds are also initialized when CUDA is available.

For the closest reproduction of the supplied results, use the same model configuration and training settings specified in this README and run the supplied notebook in a CUDA-enabled environment.

## 13. Expected Workflow

```text
                 Training Dataset
                       │
          ┌────────────┴────────────┐
          │                         │
      Ground Truth              Degradation
          │                         │
          │              Noise + Downsampling
          │                         │
          └────────────┬────────────┘
                       │
                 Noisy LR Input
                       │
                       ▼
                 ┌───────────┐
                 │  ASU-Net  │
                 └─────┬─────┘
                       │
                       ▼
                Restored HR Image
                       │
                       ▼
              PSNR / SSIM / LPIPS
```

## 14. Included Results

The submission contains restored test outputs under:

```text
restored_test_outputs/
```

Both NumPy and PNG representations are included for the generated results where available. Example visual comparisons are stored under:

```text
restored_test_outputs/visual_comparisons/
```

## 15. Notes

- The supplied model is configured for **grayscale images**.
- The supported restoration scale is **2×**.
- The inference script rejects scales other than 2.
- GPU inference is recommended for faster processing.
- `requirements.txt` contains the environment packages captured from the training environment; a minimal environment only needs the packages required by the model and the specific evaluation options being used.

## 16. Citation / Attribution

If this implementation is used in a report, paper, competition submission, or project documentation, describe it as an **ASU-Net-based joint denoising and 2× super-resolution image restoration model** and reference the supplied implementation files and training configuration.
