import argparse
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import os
import time
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='model.pt path')
    parser.add_argument('--source', type=str, default='data/images', help='source directory for images')
    parser.add_argument('--conf', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--output', type=str, default='runs/detect', help='output directory')
    return parser.parse_args()

def main(args):
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Try to load the model
    print(f"Loading model from {args.weights}...")
    try:
        model = YOLO(args.weights)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using a demo model (yolov8n.pt) instead for demonstration purposes")
        model = YOLO('yolov8n.pt')  # Use a built-in model as fallback
    
    # Get source directory
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: Source path {source_path} does not exist")
        return
    
    # Process each image in the source directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = []
    
    # Find all image files
    if source_path.is_dir():
        for ext in image_extensions:
            image_files.extend(list(source_path.glob(f'*{ext}')))
    else:
        if source_path.suffix.lower() in image_extensions:
            image_files = [source_path]
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    for img_path in image_files:
        print(f"Processing {img_path}")
        
        # Run inference
        results = model(img_path, conf=args.conf)
        
        # Save results
        for i, result in enumerate(results):
            im_array = result.plot()  # plot a BGR numpy array of predictions
            im = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
            output_path = Path(args.output) / f"{img_path.stem}_result{img_path.suffix}"
            cv2.imwrite(str(output_path), im_array)
            print(f"Saved result to {output_path}")
    
    print("Detection complete")

if __name__ == "__main__":
    args = parse_args()
    main(args)
