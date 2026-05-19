import os
import numpy as np
import h5py
from torch.utils.data import Dataset
import torch

# Raw YUV file readers

def read_yuv420(filename, width, height):
    """Read a single raw YUV420 frame and return normalised float32 planes

    YUV420 layout on disk: Y plane (HxW), then U plane (H/2xW/2)
    then V plane (H/2xW/2).  All values are uint8 [0, 255]

    Normalisation:
        Y  →  [0, 1]   divided by 255
        U/V → [-1, 1]  shifted by 128, divided by 127

    Returns:
        y  : float32 (H, W)
        u  : float32 (H/2, W/2)
        v  : float32 (H/2, W/2)
    """
    frame_size = width * height
    with open(filename, 'rb') as f:
        y = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))
        u = np.frombuffer(f.read(frame_size // 4), dtype=np.uint8).reshape((height // 2, width // 2))
        v = np.frombuffer(f.read(frame_size // 4), dtype=np.uint8).reshape((height // 2, width // 2))

        y_normalized = y.astype(np.float32) / 255.0
        u_normalized = (u.astype(np.float32) - 128.0) / 127.0
        v_normalized = (v.astype(np.float32) - 128.0) / 127.0

        return y_normalized, u_normalized, v_normalized


def read_yuv444(filename, width, height):
    """Read a single raw YUV444 frame and return a stacked float32 array

    YUV444 layout: Y plane (HxW), U plane (HxW), V plane (HxW)

    Returns:
        yuv : float32 (3, H, W) 
    """
    frame_size = width * height
    with open(filename, 'rb') as f:
        y = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))
        u = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))
        v = np.frombuffer(f.read(frame_size), dtype=np.uint8).reshape((height, width))

        y_normalized = y.astype(np.float32) / 255.0
        u_normalized = (u.astype(np.float32) - 128.0) / 127.0
        v_normalized = (v.astype(np.float32) - 128.0) / 127.0

        # Stack to (3, H, W) — matches PyTorch channel-first convention
        yuv = np.stack((y_normalized, u_normalized, v_normalized), axis=0)
        return yuv
    

# PyTorch Dataset wrappers (read from pre-built HDF5 files)

class TrainDataset(Dataset):
    """Dataset for training: loads LR YUV420 planes and HR YUV444 target"""

    def __init__(self, h5_file):
        super(TrainDataset, self).__init__()
        self.h5_file = h5_file  # path to the HDF5 archive

    def __getitem__(self, idx):
        # Open the HDF5 file 
        with h5py.File(self.h5_file, 'r') as f:
            lr_y = f['lr_y'][idx]
            lr_u = f['lr_u'][idx]
            lr_v = f['lr_v'][idx]
            hr   = f['hr'][idx]
            return (
                torch.tensor(lr_y, dtype=torch.float32),
                torch.tensor(lr_u, dtype=torch.float32),
                torch.tensor(lr_v, dtype=torch.float32),
                torch.tensor(hr,   dtype=torch.float32),
            )

    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr_y'])


class ValDataset(Dataset):
    """Dataset for validation: same structure as TrainDataset"""

    def __init__(self, h5_file):
        super(ValDataset, self).__init__()
        self.h5_file = h5_file

    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            lr_y = f['lr_y'][idx]
            lr_u = f['lr_u'][idx]
            lr_v = f['lr_v'][idx]
            hr   = f['hr'][idx]
            return (
                torch.tensor(lr_y, dtype=torch.float32),
                torch.tensor(lr_u, dtype=torch.float32),
                torch.tensor(lr_v, dtype=torch.float32),
                torch.tensor(hr,   dtype=torch.float32),
            )

    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr_y'])


# HDF5 dataset builders

def training_data(train_path_lr, train_path_hr, out_path, width, height):
    """Build an HDF5 training archive from matched YUV420 / YUV444 file pairs

    Args:
        train_path_lr : directory of raw YUV420 files
        train_path_hr : directory of raw YUV444 files
        out_path      : output .h5 file path
        width, height : frame dimensions
    """
    lr_files = sorted(os.listdir(train_path_lr))
    hr_files = sorted(os.listdir(train_path_hr))
    num = len(lr_files)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("lr_y", shape=(num, 1, height,   width),   dtype=np.float32)
        f.create_dataset("lr_u", shape=(num, 1, height//2, width//2), dtype=np.float32)
        f.create_dataset("lr_v", shape=(num, 1, height//2, width//2), dtype=np.float32)
        f.create_dataset("hr",   shape=(num, 3, height,   width),   dtype=np.float32)

        for i in range(num):
            lr_path = os.path.join(train_path_lr, lr_files[i])
            hr_path = os.path.join(train_path_hr, hr_files[i])

            lr_y, lr_u, lr_v = read_yuv420(lr_path, width, height)
            hr = read_yuv444(hr_path, width, height)

            # Add a channel dimension (1, H, W) before storing
            f["lr_y"][i] = lr_y[np.newaxis]
            f["lr_u"][i] = lr_u[np.newaxis]
            f["lr_v"][i] = lr_v[np.newaxis]
            f["hr"][i]   = hr


def val_data(val_path_lr, val_path_hr, out_path, width, height):
    """Build an HDF5 validation archive.  Identical logic to training_data"""
    lr_files = sorted(os.listdir(val_path_lr))
    hr_files = sorted(os.listdir(val_path_hr))
    num = len(lr_files)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("lr_y", shape=(num, 1, height,   width),   dtype=np.float32)
        f.create_dataset("lr_u", shape=(num, 1, height//2, width//2), dtype=np.float32)
        f.create_dataset("lr_v", shape=(num, 1, height//2, width//2), dtype=np.float32)
        f.create_dataset("hr",   shape=(num, 3, height,   width),   dtype=np.float32)

        for i in range(num):
            lr_path = os.path.join(val_path_lr, lr_files[i])
            hr_path = os.path.join(val_path_hr, hr_files[i])

            lr_y, lr_u, lr_v = read_yuv420(lr_path, width, height)
            hr = read_yuv444(hr_path, width, height)

            f["lr_y"][i] = lr_y[np.newaxis]
            f["lr_u"][i] = lr_u[np.newaxis]
            f["lr_v"][i] = lr_v[np.newaxis]
            f["hr"][i]   = hr
