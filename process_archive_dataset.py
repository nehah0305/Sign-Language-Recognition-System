"""
Process the new archive dataset
Organize and prepare for model training
"""

import shutil
from pathlib import Path
import numpy as np
from PIL import Image

def process_archive_dataset():
    """
    Process archive (4) dataset into train/test split
    Handle the 29 classes with 3,000 images each
    """
    
    source_train = Path('archive (4)/asl_alphabet_train/asl_alphabet_train')
    source_test = Path('archive (4)/asl_alphabet_test/asl_alphabet_test')
    output_dir = Path('data/asl_archive_dataset')
    
    # Create output directories
    train_dir = output_dir / 'train'
    test_dir = output_dir / 'test'
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("PROCESSING ARCHIVE DATASET")
    print("="*60)
    
    # Get all classes
    classes = sorted([d.name for d in source_train.iterdir() if d.is_dir()])
    
    print(f"\nFound {len(classes)} classes")
    print(f"Classes: {classes}\n")
    
    # Map class names for consistency (1-letter + special classes)
    class_mapping = {}
    for cls in classes:
        # Keep original names: A-Z, space, del, nothing
        class_mapping[cls] = cls
    
    # Process training data: split 80/20
    total_train = 0
    total_test_split = 0
    
    for class_name in classes:
        source_class = source_train / class_name
        target_class_train = train_dir / class_name
        target_class_test = test_dir / class_name
        
        target_class_train.mkdir(exist_ok=True)
        target_class_test.mkdir(exist_ok=True)
        
        # Get all images
        images = sorted(list(source_class.glob('*')))
        images = [f for f in images if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        # 80/20 split
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        test_images = images[split_idx:]
        
        # Copy images
        for img in train_images:
            shutil.copy2(img, target_class_train / img.name)
        
        for img in test_images:
            shutil.copy2(img, target_class_test / img.name)
        
        total_train += len(train_images)
        total_test_split += len(test_images)
        
        print(f"✓ {class_name}: {len(train_images)} train, {len(test_images)} test")
    
    print(f"\n{'='*60}")
    print(f"Total: {total_train:,} training, {total_test_split:,} test images")
    print(f"Classes: {len(classes)}")
    print(f"{'='*60}")
    print(f"\nDataset saved to: {output_dir}")
    print(f"Train: {train_dir}")
    print(f"Test: {test_dir}")
    
    return output_dir


if __name__ == "__main__":
    output_dir = process_archive_dataset()
    print("\n✅ Dataset processing complete!")
