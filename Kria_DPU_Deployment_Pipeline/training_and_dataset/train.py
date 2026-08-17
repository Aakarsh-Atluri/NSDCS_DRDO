import os
import argparse
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
import numpy as np
from model import HardwareFriendlyRestormer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(name)s | %(message)s')
logger = logging.getLogger("train")

# Safe tqdm fallback
try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable
        def __iter__(self):
            return iter(self.iterable)
        def set_postfix(self, *args, **kwargs):
            pass

# ==========================================
# GPU Metric Functions
# ==========================================
def torch_psnr(x, y):
    """Computes Peak Signal-to-Noise Ratio on torch tensors in [0, 1] range."""
    mse = torch.mean((x - y) ** 2)
    if mse == 0:
        return float('inf')
    return (10 * torch.log10(1.0 / mse)).item()


def _create_ssim_window(window_size, channel):
    coords = torch.arange(window_size).float() - window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    gauss = gauss / gauss.sum()
    _1D_window = gauss.unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def torch_ssim(img1, img2, window_size=11):
    """Computes Structural Similarity Index on torch tensors in [0, 1] range."""
    channels = img1.size(1)
    window = _create_ssim_window(window_size, channels).to(img1.device)
    
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channels)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channels)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channels) - mu1_mu2
    
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


class SpectralDataset(Dataset):
    """Custom Dataset to load pre-cropped 256x256 image patch pairs (degraded -> target) using PIL"""
    def __init__(self, root_dir, split="train"):
        self.input_dir = os.path.join(root_dir, split, "input")
        self.target_dir = os.path.join(root_dir, split, "target")
        
        if not os.path.exists(self.input_dir):
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}")
            
        self.filenames = [f for f in os.listdir(self.input_dir) if f.endswith('.png')]
        logger.info(f"Loaded {len(self.filenames)} patch pairs for {split} split.")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        
        # Load degraded input and target via Pillow
        inp_img = Image.open(os.path.join(self.input_dir, filename)).convert('RGB')
        tar_img = Image.open(os.path.join(self.target_dir, filename)).convert('RGB')
        
        inp_np = np.array(inp_img)
        tar_np = np.array(tar_img)
        
        # Convert image matrix [H, W, C] to PyTorch Tensor [C, H, W] in [0, 1] range
        inp_tensor = torch.from_numpy(inp_np).permute(2, 0, 1).float() / 255.0
        tar_tensor = torch.from_numpy(tar_np).permute(2, 0, 1).float() / 255.0
        
        return inp_tensor, tar_tensor, filename


def evaluate(model, loader, device):
    """Evaluates the model over the validation set computing PSNR and SSIM on GPU"""
    model.eval()
    psnrs = []
    ssims = []
    
    total_eval = min(50, len(loader))
    pbar = tqdm(loader, total=total_eval, desc="Evaluating", leave=False)
    
    with torch.no_grad():
        for i, (inp, tar, _) in enumerate(pbar):
            if i >= 50: 
                break
                
            inp = inp.to(device)
            tar = tar.to(device)
            
            # Predict
            pred = torch.clamp(model(inp), 0.0, 1.0)
            
            # Calculate metrics directly on GPU tensors
            psnr_val = torch_psnr(pred, tar)
            ssim_val = torch_ssim(pred, tar)
            
            psnrs.append(psnr_val)
            ssims.append(ssim_val)
            
            pbar.set_postfix({'psnr': f"{psnr_val:.2f}"})
            
    return np.mean(psnrs), np.mean(ssims)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using execution device: {device}")
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    train_dataset = SpectralDataset(args.dataset_dir, split="train")
    val_dataset = SpectralDataset(args.dataset_dir, split="val")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    model = HardwareFriendlyRestormer(base_channels=args.base_channels).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    if args.loss_type == "l1":
        criterion = nn.L1Loss()
    elif args.loss_type == "mse":
        criterion = nn.MSELoss()
    elif args.loss_type == "hybrid":
        l1_loss = nn.L1Loss()
        mse_loss = nn.MSELoss()
        criterion = lambda pred, tar: l1_loss(pred, tar) + 20.0 * mse_loss(pred, tar)
        
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    best_psnr = 0.0
    
    logger.info("Starting training loop...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{args.epochs}]", leave=False)
        
        for batch_idx, (inp, tar, _) in enumerate(pbar):
            inp = inp.to(device)
            tar = tar.to(device)
            
            optimizer.zero_grad()
            pred = model(inp)
            loss = criterion(pred, tar)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        scheduler.step()
        
        avg_loss = epoch_loss / len(train_loader)
        epoch_duration = time.time() - start_time
        logger.info(f"Epoch [{epoch}/{args.epochs}] Complete | Avg Loss: {avg_loss:.4f} | Time: {epoch_duration:.1f}s")
        
        # Periodic validation
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_psnr, val_ssim = evaluate(model, val_loader, device)
            logger.info(f"[VAL RESULTS] PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f}")
            
            # Save checkpoint
            checkpoint_path = os.path.join(args.checkpoint_dir, f"restormer_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'psnr': val_psnr,
                'ssim': val_ssim
            }, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            # Track best model
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_path = os.path.join(args.checkpoint_dir, "restormer_best.pth")
                torch.save(model.state_dict(), best_path)
                logger.info(f"New best model saved ({best_psnr:.2f} dB): {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="High-Performance Restormer Training Pipeline")
    parser.add_argument("--dataset_dir", type=str, default="c:/Workspace/NSDCS/dataset", help="Path to generated synthetic dataset")
    parser.add_argument("--checkpoint_dir", type=str, default="c:/Workspace/NSDCS/checkpoints", help="Directory to save training checkpoints")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--base_channels", type=int, default=40, help="Width scale of the model (base channels)")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of data loader threads")
    parser.add_argument("--val_interval", type=int, default=5, help="Epoch interval to run validation")
    parser.add_argument("--log_interval", type=int, default=20, help="Batch logging interval")
    parser.add_argument("--loss_type", type=str, default="hybrid", choices=["l1", "mse", "hybrid"], help="Loss function type (l1, mse, or hybrid)")
    
    args = parser.parse_args()
    train(args)
