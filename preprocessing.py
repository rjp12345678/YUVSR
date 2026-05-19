import cv2
import random
import numpy as np
import torch
import os
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure


# Data augmentation

def augment_data(img):
    """Apply a random geometric augmentation to an RGB image file.

    One of four transforms is chosen uniformly at random:
        flip   — horizontal mirror
        rotate — random rotation in [-30°, +30°]
        zoom   — random scale in [0.8, 1.2] (crop-free, zero-padded borders)
        none   — identity (no change)

    Args:
        img : path to an image file readable by OpenCV
    Returns:
        augmented image as a uint8 numpy array (H, W, 3) in RGB order
    """
    img = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
    aug_type = random.choice(["flip", "rotate", "zoom", "none"])

    if aug_type == "flip":
        img = cv2.flip(img, 1)

    elif aug_type == "rotate":
        angle = random.uniform(-30, 30)
        row, col = img.shape[:2]

        MLR = cv2.getRotationMatrix2D((col / 2, row / 2), angle, 1)
        img = cv2.warpAffine(img, MLR, (col, row))

    elif aug_type == "zoom":
        zoom_scale = random.uniform(0.8, 1.2)
        row, col = img.shape[:2]

        MLR = cv2.getRotationMatrix2D((col / 2, row / 2), 0, zoom_scale)
        img = cv2.warpAffine(img, MLR, (col, row))

    return img


# Image quality metrics (UV channels only)

def psnr(img1, img2):
    """Compute average PSNR on the U and V chroma channels.

    Args:
        img1, img2 : tensors of shape (B, 3, H, W), channel order Y/U/V,
                     values in [-1, 1] (normalised chroma range).
    Returns:
        float — mean PSNR in dB over the batch
    """
    # Extract only chroma channels (indices 1 and 2)
    uv1 = img1[:, 1:3, :, :]
    uv2 = img2[:, 1:3, :, :]

    mse = torch.mean((uv1 - uv2) ** 2, dim=(1, 2, 3))  # per-sample MSE
    # PSNR = 20·log10(1/sqrt(MSE))
    psnr_uv = 20 * torch.log10(1.0 / torch.sqrt(mse)).mean().item()
    return psnr_uv


def ssim(img1, img2, device):
    """Compute average SSIM on U and V chroma channels separately, then average.

    Args:
        img1, img2 : tensors (B, 3, H, W), channel order Y/U/V, range [-1, 1]
        device     : torch.device for metric computation
    Returns:
        float — mean SSIM over U and V channels
    """
    u1, u2 = img1[:, 1:2, :, :], img2[:, 1:2, :, :]
    v1, v2 = img1[:, 2:3, :, :], img2[:, 2:3, :, :]


    ssim_metric_u = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    ssim_u = ssim_metric_u(u1, u2)

    ssim_metric_v = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    ssim_v = ssim_metric_v(v1, v2)

    return 0.5 * ssim_u + 0.5 * ssim_v   # equal-weight average over U and V


# Raw YUV tensor preparation for inference


def prepare_img_420(img, device, width, height):
    """Load a raw YUV420 file and return three float tensors ready for the model.

    Args:
        img    : path to a raw .yuv file (YUV420 planar, single frame)
        device : torch.device
        width, height : frame dimensions in pixels
    Returns:
        y_tensor : (1, 1, H,   W  )
        u_tensor : (1, 1, H/2, W/2)
        v_tensor : (1, 1, H/2, W/2)
    """
    frame_size = width * height
    with open(img, 'rb') as f:
        y = np.frombuffer(f.read(frame_size),      dtype=np.uint8).reshape((height,     width    ))
        u = np.frombuffer(f.read(frame_size // 4), dtype=np.uint8).reshape((height // 2, width // 2))
        v = np.frombuffer(f.read(frame_size // 4), dtype=np.uint8).reshape((height // 2, width // 2))

        y_normalized = y.astype(np.float32) / 255.0
        u_normalized = (u.astype(np.float32) - 128.0) / 127.0
        v_normalized = (v.astype(np.float32) - 128.0) / 127.0

        # Add batch and channel dims: (H, W) → (1, 1, H, W)
        y_tensor = torch.from_numpy(y_normalized).to(device).unsqueeze(0).unsqueeze(0)
        u_tensor = torch.from_numpy(u_normalized).to(device).unsqueeze(0).unsqueeze(0)
        v_tensor = torch.from_numpy(v_normalized).to(device).unsqueeze(0).unsqueeze(0)

        return y_tensor, u_tensor, v_tensor


def prepare_img_444(img, device, width, height):
    """Load a raw YUV444 file and return a single float tensor.

    Args:
        img    : path to a raw .yuv file (YUV444 planar, single frame)
        device : torch.device
        width, height : frame dimensions in pixels
    Returns:
        yuv : (1, 3, H, W) — batch-first channel-first tensor
    """
    frame_size = width * height
    with open(img, 'rb') as f:
        y = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))
        u = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))
        v = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))

        y_normalized = y.astype(np.float32) / 255.0
        u_normalized = (u.astype(np.float32) - 128.0) / 127.0
        v_normalized = (v.astype(np.float32) - 128.0) / 127.0

        yuv = np.stack((y_normalized, u_normalized, v_normalized), axis=0)  # (3, H, W)
        yuv = torch.from_numpy(yuv).to(device).unsqueeze(0)                 # (1, 3, H, W)
        return yuv


# Output

def save_yuv444(y, u, v, out_dir, filename):
    """Write three uint8 arrays to a raw YUV444 file"""

    filepath = os.path.join(out_dir, filename)
    with open(filepath, 'wb') as f:
        f.write(y.tobytes())
        f.write(u.tobytes())
        f.write(v.tobytes())


def yuv2rgb(yuv_sr, yuv_420, yuv_444, yuv_bicubic):
    """Denormalise four YUV tensors and convert them to uint8 RGB numpy arrays.

    Also saves the YUVSR and bicubic outputs as raw YUV444 files in out/.

    Args:
        yuv_sr, yuv_420, yuv_444, yuv_bicubic : (1, 3, H, W) float tensors
    Returns:
        rgb_sr, rgb_420, rgb_444, rgb_bicubic : (H, W, 3) uint8 RGB arrays
    """

    def _to_uint8_yuv(tensor):
        """Squeeze batch, move to CPU, and denormalise to uint8 planes."""
        arr = tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
        y = (arr[:, :, 0] * 255.0).clip(0, 255).astype(np.uint8)
        u = (arr[:, :, 1] * 127.0 + 128.0).clip(0, 255).astype(np.uint8)
        v = (arr[:, :, 2] * 127.0 + 128.0).clip(0, 255).astype(np.uint8)
        return y, u, v

    # YUVSR output
    y, u, v = _to_uint8_yuv(yuv_sr)
    save_yuv444(y, u, v, "out/", "test_yuvsr.yuv")
    yuv_sr = np.stack([y, u, v], axis=2)

    # Nearest-neighbour 42
    y, u, v = _to_uint8_yuv(yuv_420)
    yuv_420 = np.stack([y, u, v], axis=2)

    # Ground-truth 444
    y, u, v = _to_uint8_yuv(yuv_444)
    yuv_444 = np.stack([y, u, v], axis=2)

    # Bicubic baseline
    y, u, v = _to_uint8_yuv(yuv_bicubic)
    save_yuv444(y, u, v, "out/", "test_bicubic.yuv")
    yuv_bicubic = np.stack([y, u, v], axis=2)

    # Convert YUV stacks to RGB
    rgb_sr      = cv2.cvtColor(yuv_sr,      cv2.COLOR_YUV2RGB)
    rgb_420     = cv2.cvtColor(yuv_420,     cv2.COLOR_YUV2RGB)
    rgb_444     = cv2.cvtColor(yuv_444,     cv2.COLOR_YUV2RGB)
    rgb_bicubic = cv2.cvtColor(yuv_bicubic, cv2.COLOR_YUV2RGB)
    return rgb_sr, rgb_420, rgb_444, rgb_bicubic
