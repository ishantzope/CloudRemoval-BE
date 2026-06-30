import os
import argparse
import torch
import cv2
import numpy as np
from PIL import Image

from app.services.reconstruction import reconstruct_image
from app.services.cloud_detector import detect_clouds_threshold
from app.utils.metrics import calculate_psnr, calculate_ssim, calculate_sam
from app.utils.visualization import create_comparison_image

def run_offline_inference(args):
    """Run cloud detection and removal offline on a specified image."""
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input image not found: {args.input_path}")
        
    print(f"Loading image: {args.input_path}")
    
    # Create outputs folder if not exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Execute pipeline
    print(f"Running reconstruction using {args.model}...")
    reconstructed_path, mask_path = reconstruct_image(
        image_path=args.input_path,
        model_id=args.model,
        checkpoint_path=args.checkpoint
    )
    
    # Read files for metrics calculation and visualization
    original = cv2.imread(args.input_path)
    reconstructed = cv2.imread(reconstructed_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Calculate metrics
    psnr_val = calculate_psnr(original, reconstructed)
    ssim_val = calculate_ssim(original, reconstructed)
    sam_val = calculate_sam(original, reconstructed)
    
    print("\n--- Evaluation Metrics ---")
    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    print(f"SAM:  {sam_val:.4f} rad")
    print("--------------------------\n")
    
    # Generate side by side comparison
    comparison_path = os.path.join(args.output_dir, f"comparison_{os.path.basename(args.input_path)}")
    create_comparison_image(original, mask, reconstructed, comparison_path)
    print(f"Comparison visualization saved to: {comparison_path}")
    print(f"Mask saved to: {mask_path}")
    print(f"Reconstructed image saved to: {reconstructed_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud Removal AI inference script")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input cloudy image")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "pix2pix", "diffusion"], help="Model model selection")
    parser.add_argument("--checkpoint", type=str, default="backend/checkpoints/best_model.pth", help="Path to model weights checkpoint")
    parser.add_argument("--output_dir", type=str, default="backend/outputs", help="Directory to save output files")
    
    args = parser.parse_args()
    run_offline_inference(args)
