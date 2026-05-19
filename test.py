import argparse
import matplotlib.pyplot as plt
import cv2
import torch
import torch.backends.cudnn as cudnn
import numpy as np

from model import YUVSR
from preprocessing import psnr, ssim, prepare_img_420, prepare_img_444, yuv2rgb


def test_image(model, device, img_420, img_444, width, height):
    """Run inference on a single YUV420 frame and return four comparable tensors

    Args:
        model      : loaded YUVSR instance in eval mode
        device     : torch.device
        img_420    : path to raw YUV420 file
        img_444    : path to raw YUV444 ground-truth file
        width, height : frame dimensions in pixels

    Returns:
        yuv_sr, yuv_420, yuv_444, yuv_bicubic : (1, 3, H, W) float tensors
    """
    # Load inputs
    y, u, v   = prepare_img_420(img_420, device, width, height)
    yuv_444   = prepare_img_444(img_444, device, width, height)

    with torch.no_grad():
        yuv_sr = model(y, u, v).clamp(-1, 1)  # clamp to normalised chroma range

    # Squeeze spatial arrays for OpenCV resize operations
    y_np = y.squeeze().cpu().numpy()   # (H,   W  )
    u_np = u.squeeze().cpu().numpy()   # (H/2, W/2)
    v_np = v.squeeze().cpu().numpy()   # (H/2, W/2)

    # Nearest-neighbour baseline
    u_nn = cv2.resize(u_np, (y_np.shape[1], y_np.shape[0]), interpolation=cv2.INTER_NEAREST)
    v_nn = cv2.resize(v_np, (y_np.shape[1], y_np.shape[0]), interpolation=cv2.INTER_NEAREST)
    yuv_420 = torch.from_numpy(
        np.stack([y_np, u_nn, v_nn], axis=0)
    ).unsqueeze(0).to(device)  # (1, 3, H, W)

    # Bicubic baseline
    u_bic = cv2.resize(u_np, (y_np.shape[1], y_np.shape[0]), interpolation=cv2.INTER_CUBIC)
    v_bic = cv2.resize(v_np, (y_np.shape[1], y_np.shape[0]), interpolation=cv2.INTER_CUBIC)
    yuv_bicubic = torch.from_numpy(
        np.stack([y_np, u_bic, v_bic], axis=0)
    ).unsqueeze(0).to(device)  # (1, 3, H, W)

    return yuv_sr, yuv_420, yuv_444, yuv_bicubic


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="YUVSR single-image inference and evaluation")
    parser.add_argument('--weights',       type=str, required=True, help='Path to .pth checkpoint')
    parser.add_argument('--input_yuv420',  type=str, required=True, help='Input YUV420 raw file')
    parser.add_argument('--input_yuv444',  type=str, required=True, help='Ground-truth YUV444 raw file')
    parser.add_argument('--width',         type=int, required=True, help='Frame width in pixels')
    parser.add_argument('--height',        type=int, required=True, help='Frame height in pixels')
    args = parser.parse_args()

    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Build model and load weights
    model = YUVSR().to(device)
    state_dict = torch.load(args.weights, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # Run inference
    yuv_sr, yuv_420, yuv_444, yuv_bicubic = test_image(
        model, device,
        args.input_yuv420, args.input_yuv444,
        args.width, args.height
    )

    # Convert all outputs to uint8 RGB for saving
    rgb_sr, rgb_420, rgb_444, rgb_bicubic = yuv2rgb(yuv_sr, yuv_420, yuv_444, yuv_bicubic)

    # Save PNG visualisations
    import os; os.makedirs("out", exist_ok=True)
    plt.imsave("out/test_yuvsr.png",   rgb_sr)
    plt.imsave("out/test_yuv420.png",  rgb_420)
    plt.imsave("out/test_yuv444.png",  rgb_444)
    plt.imsave("out/test_bicubic.png", rgb_bicubic)

    # Metrics: bicubic baseline
    psnr_bicubic = psnr(yuv_bicubic, yuv_444)
    ssim_bicubic = ssim(yuv_bicubic, yuv_444, device)
    print(f"Bicubic  — PSNR: {psnr_bicubic:.4f} dB  SSIM: {ssim_bicubic:.4f}")

    # Metrics: YUVSR
    psnr_sr = psnr(yuv_sr, yuv_444)
    ssim_sr = ssim(yuv_sr, yuv_444, device)
    print(f"YUVSR    — PSNR: {psnr_sr:.4f} dB  SSIM: {ssim_sr:.4f}")

    # Delta vs bicubic for quick comparison
    print(f"Δ PSNR: +{psnr_sr - psnr_bicubic:.4f} dB  "
          f"Δ SSIM: +{ssim_sr - ssim_bicubic:.4f}")
