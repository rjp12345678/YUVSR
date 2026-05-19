import argparse
import numpy as np
import os
import torch
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure

from torch import nn
from torch.utils.data.dataloader import DataLoader
from torch.optim import Adam
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

from dataset import TrainDataset, ValDataset
from model import YUVSR
from preprocessing import psnr, ssim


# Loss functions

def loss_edge(sr_uv, hr_uv, device):
    """Sobel-based edge loss on the chroma channels.

    Computes the L1 distance between the edge magnitude maps of the
    super-resolved and ground-truth UV tensors.  This encourages the
    network to reproduce sharp chroma transitions — critical for screen
    content.

    Args:
        sr_uv : (B, 2, H, W) — predicted U and V channels
        hr_uv : (B, 2, H, W) — ground-truth U and V channels
        device : torch.device
    Returns:
        scalar edge loss
    """
    # Horizontal and vertical Sobel kernels (3×3), applied per-channel via grouped conv
    sobel_x = torch.tensor([[1, 0, -1],
                             [2, 0, -2],
                             [1, 0, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[1,  2,  1],
                             [0,  0,  0],
                             [-1, -2, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)

    def gradient(img):
        """Compute per-pixel gradient magnitude for each channel independently."""

        grad_x = F.conv2d(img, sobel_x.expand(img.size(1), 1, 3, 3),
                          padding=1, groups=img.size(1))
        grad_y = F.conv2d(img, sobel_y.expand(img.size(1), 1, 3, 3),
                          padding=1, groups=img.size(1))
        # epsilon = 1e-6 inside sqrt for numerical stability
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

    grad_sr = gradient(sr_uv)
    grad_hr = gradient(hr_uv)
    return F.l1_loss(grad_sr, grad_hr)


# Train loops

def train(model, dataloader, loss_fn, optimizer, device, scheduler):
    """Run one full training epoch.

    Combined loss:
        L = L_base(UV) + 0.1 * (1 - SSIM(UV)) + 0.05 * L_edge(UV)


    Args:
        model      : YUVSR instance
        dataloader : training DataLoader
        loss_fn    : nn.MSELoss or nn.L1Loss
        optimizer  : Adam optimiser
        device     : torch.device
        scheduler  : LR scheduler
    Returns:
        avg_train_loss : float — mean loss over all batches
    """
    model.train()
    train_loss = 0

    for i, data in enumerate(dataloader):
        lr_y, lr_u, lr_v, hr = data
        lr_y, lr_u, lr_v, hr = (
            lr_y.to(device), lr_u.to(device), lr_v.to(device), hr.to(device)
        )

        optimizer.zero_grad()
        sr = model(lr_y, lr_u, lr_v)  # (B, 3, H, W)

        # Loss is computed only on chroma channels (indices 1 and 2)
        sr_uv = sr[:, 1:3, :, :]
        hr_uv = hr[:, 1:3, :, :]

        loss_ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

        loss = (
            loss_fn(sr_uv, hr_uv)                        
            + 0.1  * (1 - loss_ssim(sr_uv, hr_uv))    
            + 0.05 * loss_edge(sr_uv, hr_uv, device)     # chroma edge sharpness
        )

        loss.backward()
        optimizer.step()
        scheduler.step()   # step every iteration 
        train_loss += loss.item()

    avg_train_loss = train_loss / len(dataloader)
    return avg_train_loss


# Validation loops
def validate(model, dataloader, device):
    """Evaluate model on the validation set.

    Args:
        model      : YUVSR instance
        dataloader : validation DataLoader
        device     : torch.device
    Returns:
        avg_psnr : float — mean PSNR over all batches
        avg_ssim : float — mean SSIM over all batches
    """
    model.eval()
    psnr_sum = 0.0
    ssim_sum = 0.0

    with torch.no_grad():   # disable gradient tracking for inference
        for i, data in enumerate(dataloader):
            lr_y, lr_u, lr_v, hr = data
            lr_y, lr_u, lr_v, hr = (
                lr_y.to(device), lr_u.to(device), lr_v.to(device), hr.to(device)
            )

            sr = model(lr_y, lr_u, lr_v)

            psnr_sum += psnr(sr, hr)
            ssim_sum += ssim(sr, hr, device)

    avg_psnr = psnr_sum / len(dataloader)
    avg_ssim = ssim_sum / len(dataloader)
    return avg_psnr, avg_ssim

# Training

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train YUVSR network")
    parser.add_argument('--train',      type=str,   required=True,  help='Training dataset h5 file')
    parser.add_argument('--val',        type=str,   required=True,  help='Validation dataset h5 file')
    parser.add_argument('--out',        type=str,   required=True,  help='Checkpoint output folder')
    parser.add_argument('--weights',    type=str,   default=None,   help='Resume from checkpoint .pth')
    parser.add_argument('--batch-size', type=int,   default=16,     help='Training batch size')
    parser.add_argument('--lr',         type=float, default=0.01,   help='Initial learning rate')
    parser.add_argument('--epochs',     type=int,   default=500,    help='Number of training epochs')
    parser.add_argument('--loss',       type=str,   default='mse',  help='Base loss: mae or mse')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    cudnn.benchmark = True  # auto-tune cuDNN kernels for fixed input sizes
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = YUVSR().to(device)

    # Optionally resume from a saved checkpoint
    if args.weights is not None:
        state_dict = torch.load(args.weights, weights_only=True)
        model.load_state_dict(state_dict)

    criterion = nn.MSELoss() if args.loss == 'mse' else nn.L1Loss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    # LR schedule: halve the learning rate after 40 % of training
    lambda1 = lambda epoch: 0.5 if epoch > args.epochs // 5 * 2 else 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lambda1)


    train_dataset   = TrainDataset(args.train)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, pin_memory=True)

    val_dataset   = ValDataset(args.val)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    best_psnr   = 0.0
    train_losses, train_psnrs, train_ssims = [], [], []

    for epoch in range(1, args.epochs + 1):
        train_loss          = train(model, train_dataloader, criterion, optimizer, device, scheduler)
        val_psnr, val_ssim  = validate(model, val_dataloader, device)

        train_losses.append(train_loss)
        train_psnrs.append(val_psnr)
        train_ssims.append(val_ssim)

        # Save best checkpoint based on validation PSNR
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), os.path.join(args.out, 'best_model.pth'))

        print(f"Epoch [{epoch}/{args.epochs}]  "
              f"Loss: {train_loss:.6f}  "
              f"PSNR: {val_psnr:.4f} dB  "
              f"SSIM: {val_ssim:.4f}")

    # Save final checkpoint and training curves
    torch.save(model.state_dict(), os.path.join(args.out, f'epoch_{args.epochs}.pth'))

    os.makedirs('plot_data', exist_ok=True)
    np.save(f'plot_data/train_losses_{args.epochs}.npy', np.array(train_losses, dtype=np.float32))
    np.save(f'plot_data/train_psnr_{args.epochs}.npy',   np.array(train_psnrs,  dtype=np.float32))
    np.save(f'plot_data/train_ssim_{args.epochs}.npy',   np.array(train_ssims,  dtype=np.float32))
