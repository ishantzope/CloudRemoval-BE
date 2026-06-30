import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

from app.models.unet import UNet
from app.models.pix2pix import Pix2PixGenerator, Pix2PixDiscriminator

class CloudDataset(Dataset):
    """Custom dataset for loading paired cloudy and clear imagery."""
    def __init__(self, cloudy_dir, clear_dir, transform=None):
        self.cloudy_dir = cloudy_dir
        self.clear_dir = clear_dir
        self.filenames = [f for f in os.listdir(cloudy_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
        self.transform = transform or transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        file_name = self.filenames[idx]
        cloudy_path = os.path.join(self.cloudy_dir, file_name)
        clear_path = os.path.join(self.clear_dir, file_name)
        
        cloudy_img = Image.open(cloudy_path).convert("RGB")
        clear_img = Image.open(clear_path).convert("RGB")
        
        # Apply transformation
        cloudy_tensor = self.transform(cloudy_img)
        clear_tensor = self.transform(clear_img)
        
        return cloudy_tensor, clear_tensor

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # Create output checkpoints folder
    os.makedirs("checkpoints", exist_ok=True)
    
    # Initialize DataLoader
    dataset = CloudDataset(
        cloudy_dir=os.path.join(args.data_dir, "train", "cloudy"),
        clear_dir=os.path.join(args.data_dir, "train", "clear")
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    
    # Initialize Model
    if args.model == "unet":
        model = UNet(n_channels=3, n_classes=3).to(device)
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    elif args.model == "pix2pix":
        # In a real Pix2Pix GAN, we train a generator and a discriminator.
        # This is a stub showing initialization
        model = Pix2PixGenerator(input_nc=3, output_nc=3).to(device)
        netD = Pix2PixDiscriminator(input_nc=6).to(device)
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    else:
        raise ValueError(f"Unknown model: {args.model}")
        
    print(f"Starting training loop for {args.model}...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        
        # Wrapped loop with progress bar
        loop = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for cloudy, clear in loop:
            cloudy, clear = cloudy.to(device), clear.to(device)
            
            optimizer.zero_grad()
            outputs = model(cloudy)
            loss = criterion(outputs, clear)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * cloudy.size(0)
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch} finished. Average Loss: {epoch_loss:.4f}")
        
        # Save checkpoints
        torch.save(model.state_dict(), f"checkpoints/best_model.pth")
        print(f"Saved checkpoint: checkpoints/best_model.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud Removal AI training script")
    parser.add_argument("--data_dir", type=str, default="datasets", help="Path to datasets folder")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "pix2pix"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    
    args = parser.parse_args()
    
    # Ensure standard directories exist
    os.makedirs(os.path.join(args.data_dir, "train", "cloudy"), exist_ok=True)
    os.makedirs(os.path.join(args.data_dir, "train", "clear"), exist_ok=True)
    
    train(args)
