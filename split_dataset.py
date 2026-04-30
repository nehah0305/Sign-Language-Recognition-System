"""
Split ASL Dataset into Train/Test
Organizes the class folders into train (70%) and test (30%)
"""

import os
import shutil
from pathlib import Path
import random

def split_dataset(source_dir, output_dir, train_ratio=0.7):
    """
    Split dataset into train/test folders
    
    Args:
        source_dir: Directory with class folders
        output_dir: Output root directory
        train_ratio: Proportion for training (default 0.7 = 70% train, 30% test)
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Create train/test directories
    train_dir = output_path / 'train'
    test_dir = output_path / 'test'
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all class directories
    class_dirs = [d for d in source_path.iterdir() if d.is_dir()]
    class_dirs = sorted([d for d in class_dirs if d.name != 'asl_dataset'])  # Skip nested folder
    
    print(f"Found {len(class_dirs)} classes")
    print(f"Splitting: {int(train_ratio*100)}% train, {int((1-train_ratio)*100)}% test")
    
    total_train = 0
    total_test = 0
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Get all images in class
        images = list(class_dir.glob('*'))
        images = [f for f in images if f.is_file()]
        
        if not images:
            print(f"⚠️  {class_name}: No images found")
            continue
        
        # Shuffle and split
        random.shuffle(images)
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        test_images = images[split_idx:]
        
        # Create class folders in train/test
        train_class_dir = train_dir / class_name
        test_class_dir = test_dir / class_name
        train_class_dir.mkdir(exist_ok=True)
        test_class_dir.mkdir(exist_ok=True)
        
        # Copy images
        for img in train_images:
            shutil.copy2(img, train_class_dir / img.name)
        
        for img in test_images:
            shutil.copy2(img, test_class_dir / img.name)
        
        total_train += len(train_images)
        total_test += len(test_images)
        
        print(f"✓ {class_name}: {len(train_images)} train, {len(test_images)} test")
    
    print(f"\n{'='*50}")
    print(f"Total: {total_train} training, {total_test} test images")
    print(f"{'='*50}")
    print(f"Train directory: {train_dir}")
    print(f"Test directory: {test_dir}")


if __name__ == "__main__":
    source = "asl_dataset"
    output = "data/asl_dataset_split"
    
    print("🔄 Splitting ASL dataset...")
    split_dataset(source, output, train_ratio=0.7)
    print("\n✅ Dataset split complete!")
