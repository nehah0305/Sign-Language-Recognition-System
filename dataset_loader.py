"""
Dataset Loader Module
Handles downloading and loading the ASL Alphabet Dataset from Kaggle
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
import urllib.request
import zipfile
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatasetLoader:
    """Load and manage the ASL Alphabet Dataset"""
    
    def __init__(self, data_dir='data', img_size=64):
        """
        Initialize dataset loader
        
        Args:
            data_dir: Directory to store dataset
            img_size: Size to resize images to (default: 64x64)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.img_size = img_size
        self.class_names = None
        self.num_classes = 0
        
    def load_dataset_from_directory(self, train_dir, test_dir=None):
        """
        Load dataset from local directory structure
        
        Expected structure:
            train_dir/
                A/
                    img1.jpg
                    img2.jpg
                B/
                    img1.jpg
                ...
        
        Args:
            train_dir: Path to training directory
            test_dir: Path to test directory (optional)
            
        Returns:
            X_train, y_train, X_test, y_test, class_names
        """
        logger.info(f"Loading dataset from {train_dir}")
        
        train_dir = self._resolve_split_directory(Path(train_dir), split_name='train')
        X_train, y_train, class_names = self._load_images_from_dir(train_dir)
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        logger.info(f"Found {self.num_classes} classes: {class_names}")
        logger.info(f"Training set size: {len(X_train)}")
        
        if test_dir:
            test_dir = self._resolve_split_directory(Path(test_dir), split_name='test')
            X_test, y_test, _ = self._load_images_from_dir(test_dir, class_names)
            logger.info(f"Test set size: {len(X_test)}")
            return X_train, y_train, X_test, y_test, class_names
        else:
            # If no test directory, split training data
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            logger.info(f"Split data: Train={len(X_train)}, Test={len(X_test)}")
            return X_train, y_train, X_test, y_test, class_names

    def _resolve_split_directory(self, path, split_name='train'):
        """
        Resolve a dataset split directory.

        Supports both direct split paths (for example, Train or test) and a
        base dataset directory that contains split folders.
        """
        split_candidates = []
        if split_name.lower() == 'train':
            split_candidates = ['train', 'Train', 'asl_alphabet_train', 'ASL_Alphabet_Train']
        else:
            split_candidates = ['test', 'Test', 'asl_alphabet_test', 'ASL_Alphabet_Test']

        if path.exists() and path.is_dir():
            child_dirs = [child for child in path.iterdir() if child.is_dir()]
            child_names = {child.name.lower() for child in child_dirs}

            # If the path contains split folders, prefer them over the root.
            for candidate in split_candidates:
                if candidate.lower() in child_names:
                    return path / candidate

            # Otherwise treat the path itself as the split directory.
            return path

        for candidate in split_candidates:
            candidate_path = path / candidate
            if candidate_path.exists() and candidate_path.is_dir():
                return candidate_path

        raise FileNotFoundError(
            f"Could not find a {split_name} directory at '{path}'. "
            f"Expected one of: {', '.join(split_candidates)}"
        )
    
    def _load_images_from_dir(self, directory, class_names=None):
        """
        Load images from directory structure
        
        Args:
            directory: Path to directory
            class_names: List of class names (if known)
            
        Returns:
            images array, labels array, class names
        """
        images = []
        labels = []
        
        # Get class names from subdirectories
        if class_names is None:
            class_names = sorted([d.name for d in directory.iterdir() if d.is_dir()])
        
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
        
        total_images = 0
        for class_name in class_names:
            class_dir = directory / class_name
            if not class_dir.exists():
                logger.warning(f"Class directory not found: {class_dir}")
                continue
                
            class_images = 0
            for img_path in class_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img = img.resize((self.img_size, self.img_size))
                        img_array = np.array(img)
                        
                        images.append(img_array)
                        labels.append(class_to_idx[class_name])
                        class_images += 1
                        total_images += 1
                    except Exception as e:
                        logger.warning(f"Failed to load image {img_path}: {e}")
                        continue
            
            logger.info(f"Loaded {class_images} images for class '{class_name}'")
        
        logger.info(f"Total images loaded: {total_images}")
        return np.array(images), np.array(labels), class_names
    
    def download_sample_dataset(self):
        """
        Download a sample ASL Alphabet dataset from a public source
        This is a placeholder - in real usage, manually download from Kaggle
        
        Instructions:
        1. Visit: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
        2. Download the dataset
        3. Extract to the 'data' directory
        """
        logger.info("Dataset download instructions:")
        logger.info("1. Visit: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
        logger.info("2. Download the dataset (requires Kaggle account)")
        logger.info("3. Extract to: ./data/asl_alphabet/")
        logger.info("4. Directory structure should be:")
        logger.info("   data/")
        logger.info("   ├── asl_alphabet/")
        logger.info("   │   ├── asl_alphabet_train/")
        logger.info("   │   │   ├── A/")
        logger.info("   │   │   ├── B/")
        logger.info("   │   │   └── ...")
        logger.info("   │   └── asl_alphabet_test/")
        logger.info("   │       ├── A/")
        logger.info("   │       ├── B/")
        logger.info("   │       └── ...")


def create_synthetic_dataset(num_samples=1000, num_classes=26, img_size=64):
    """
    Create a synthetic dataset for testing (when real dataset unavailable)
    
    Args:
        num_samples: Total number of samples
        num_classes: Number of classes (26 for A-Z)
        img_size: Image size
        
    Returns:
        X, y, class_names
    """
    logger.info(f"Creating synthetic dataset: {num_samples} samples, {num_classes} classes")
    
    X = np.random.randint(0, 256, (num_samples, img_size, img_size, 3), dtype=np.uint8)
    y = np.random.randint(0, num_classes, num_samples)
    class_names = [chr(65 + i) for i in range(num_classes)]  # A-Z
    
    return X, y, class_names


if __name__ == "__main__":
    # Example usage
    loader = DatasetLoader(img_size=64)
    loader.download_sample_dataset()
