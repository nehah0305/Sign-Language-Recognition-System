"""
Preprocessing Module
Handles image normalization, augmentation, and preparation for different models
"""

import cv2
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Preprocessor:
    """Handle image preprocessing and augmentation"""
    
    def __init__(self, img_size=64):
        """Initialize preprocessor"""
        self.img_size = img_size
        
    def normalize(self, X):
        """
        Normalize images to [0, 1] range
        
        Args:
            X: Image array with values [0, 255]
            
        Returns:
            Normalized array [0, 1]
        """
        logger.info("Normalizing images to [0, 1]")
        return X.astype('float32') / 255.0
    
    def denormalize(self, X):
        """
        Denormalize images from [0, 1] to [0, 255]
        
        Args:
            X: Normalized array [0, 1]
            
        Returns:
            Denormalized array [0, 255]
        """
        return (X * 255.0).astype('uint8')
    
    def grayscale(self, X):
        """
        Convert RGB images to grayscale
        Used for traditional ML models (Random Forest, SVM)
        
        Args:
            X: RGB image array (N, H, W, 3)
            
        Returns:
            Grayscale image array (N, H, W)
        """
        logger.info("Converting images to grayscale")
        # Using standard grayscale conversion: 0.299*R + 0.587*G + 0.114*B
        gray = np.dot(X[...,:3], [0.299, 0.587, 0.114])
        return gray
    
    def preprocess_for_cnn(self, X_train, X_test, apply_augmentation=True):
        """
        Preprocess images for CNN
        - Normalize to [0, 1]
        - Optional: Apply data augmentation to training set
        
        Args:
            X_train: Training images
            X_test: Test images
            apply_augmentation: Whether to apply augmentation
            
        Returns:
            Augmented X_train, normalized X_test
        """
        logger.info("Preprocessing for CNN")
        
        # Normalize
        X_train_norm = self.normalize(X_train)
        X_test_norm = self.normalize(X_test)
        
        logger.info(f"X_train shape: {X_train_norm.shape}, range: [{X_train_norm.min():.3f}, {X_train_norm.max():.3f}]")
        logger.info(f"X_test shape: {X_test_norm.shape}, range: [{X_test_norm.min():.3f}, {X_test_norm.max():.3f}]")
        
        if apply_augmentation:
            logger.info("Applying data augmentation to training set")
            return self._apply_augmentation(X_train_norm), X_test_norm
        
        return X_train_norm, X_test_norm
    
    def _apply_augmentation(self, X_train):
        """
        Apply lightweight data augmentation using OpenCV.

        This keeps the project compatible with environments where the legacy
        Keras preprocessing utilities are unavailable.
        
        Args:
            X_train: Training images
            
        Returns:
            Augmented training images
        """
        augmented_images = []
        height, width = X_train.shape[1:3]

        for img in X_train:
            augmented_images.append(img)

            angle = np.random.uniform(-20, 20)
            rotation_matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, rotation_matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
            augmented_images.append(rotated)

            shift_x = np.random.randint(-8, 9)
            shift_y = np.random.randint(-8, 9)
            translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            shifted = cv2.warpAffine(img, translation_matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
            augmented_images.append(shifted)

            zoom_factor = np.random.uniform(0.9, 1.1)
            resized = cv2.resize(img, None, fx=zoom_factor, fy=zoom_factor, interpolation=cv2.INTER_LINEAR)
            zoomed = np.zeros_like(img)
            resized_h, resized_w = resized.shape[:2]
            if zoom_factor >= 1.0:
                start_y = max((resized_h - height) // 2, 0)
                start_x = max((resized_w - width) // 2, 0)
                zoomed = resized[start_y:start_y + height, start_x:start_x + width]
            else:
                start_y = max((height - resized_h) // 2, 0)
                start_x = max((width - resized_w) // 2, 0)
                zoomed[start_y:start_y + resized_h, start_x:start_x + resized_w] = resized
            if zoomed.shape == img.shape:
                augmented_images.append(zoomed)
        
        X_augmented = np.array(augmented_images)
        logger.info(f"Data augmentation complete: {len(X_augmented)} images")
        return X_augmented
    
    def preprocess_for_traditional_ml(self, X_train, X_test):
        """
        Preprocess images for Traditional ML (Random Forest, SVM)
        - Convert to grayscale
        - Normalize to [0, 1]
        - Flatten for feature extraction
        
        Args:
            X_train: Training images
            X_test: Test images
            
        Returns:
            Preprocessed X_train, X_test
        """
        logger.info("Preprocessing for Traditional ML models")
        
        # Convert to grayscale
        X_train_gray = self.grayscale(X_train)
        X_test_gray = self.grayscale(X_test)
        
        # Normalize
        X_train_norm = self.normalize(X_train_gray)
        X_test_norm = self.normalize(X_test_gray)
        
        logger.info(f"X_train shape: {X_train_norm.shape}")
        logger.info(f"X_test shape: {X_test_norm.shape}")
        
        return X_train_norm, X_test_norm
    
    def flatten_images(self, X):
        """
        Flatten images for ML models that require 1D input
        
        Args:
            X: Image array (N, H, W) or (N, H, W, C)
            
        Returns:
            Flattened array (N, H*W*C)
        """
        return X.reshape(X.shape[0], -1)
    
    def unflatten_images(self, X_flat, shape):
        """
        Unflatten images back to original shape
        
        Args:
            X_flat: Flattened array
            shape: Target shape (H, W) or (H, W, C)
            
        Returns:
            Reshaped array
        """
        return X_flat.reshape(X_flat.shape[0], *shape)


if __name__ == "__main__":
    # Test preprocessing
    preprocessor = Preprocessor(img_size=64)
    
    # Create test images
    X_test = np.random.randint(0, 256, (10, 64, 64, 3), dtype=np.uint8)
    
    # Test normalization
    X_norm = preprocessor.normalize(X_test)
    print(f"Normalized range: [{X_norm.min()}, {X_norm.max()}]")
    
    # Test grayscale
    X_gray = preprocessor.grayscale(X_test)
    print(f"Grayscale shape: {X_gray.shape}")
