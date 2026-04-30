"""
Feature Extraction Module
Extracts features from images for traditional ML models using HOG
"""

import numpy as np
from skimage.feature import hog
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract features from images for ML models"""
    
    def __init__(self, img_size=64):
        """Initialize feature extractor"""
        self.img_size = img_size
        
    def extract_hog_features(self, X, orientations=9, pixels_per_cell=(8, 8), 
                            cells_per_block=(2, 2), normalize=True):
        """
        Extract Histogram of Oriented Gradients (HOG) features
        
        HOG is a powerful feature descriptor that captures edge orientation
        in local regions of an image, making it ideal for object recognition.
        
        Args:
            X: Image array (N, H, W) - grayscale images
            orientations: Number of orientation bins (default: 9)
            pixels_per_cell: Size of cells in pixels (default: 8x8)
            cells_per_block: Number of cells per block (default: 2x2)
            normalize: Whether to normalize features
            
        Returns:
            HOG feature array (N, num_features)
        """
        logger.info(f"Extracting HOG features from {len(X)} images")
        logger.info(f"  Orientations: {orientations}")
        logger.info(f"  Pixels per cell: {pixels_per_cell}")
        logger.info(f"  Cells per block: {cells_per_block}")
        
        hog_features = []
        
        for i, img in enumerate(X):
            # Extract HOG descriptor
            features = hog(
                img,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                visualize=False,
                transform_sqrt=True,
                feature_vector=True
            )
            
            hog_features.append(features)
            
            if (i + 1) % 100 == 0:
                logger.info(f"  Processed {i + 1}/{len(X)} images")
        
        hog_features = np.array(hog_features)
        logger.info(f"HOG feature shape: {hog_features.shape}")
        
        # Normalize features (important for SVM and KNN)
        if normalize:
            logger.info("Normalizing HOG features")
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            hog_features = scaler.fit_transform(hog_features)
        
        return hog_features
    
    def extract_pixel_features(self, X, normalize=True):
        """
        Extract raw pixel values as features
        Simple baseline feature extraction
        
        Args:
            X: Image array (N, H, W) - grayscale images
            normalize: Whether to normalize features
            
        Returns:
            Flattened pixel feature array (N, H*W)
        """
        logger.info(f"Extracting pixel features from {len(X)} images")
        
        # Flatten images
        X_flat = X.reshape(X.shape[0], -1)
        logger.info(f"Pixel feature shape: {X_flat.shape}")
        
        # Normalize
        if normalize:
            logger.info("Normalizing pixel features")
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_flat = scaler.fit_transform(X_flat)
        
        return X_flat
    
    def extract_edge_features(self, X, normalize=True):
        """
        Extract edge-based features using Sobel operator
        
        Args:
            X: Image array (N, H, W) - grayscale images
            normalize: Whether to normalize features
            
        Returns:
            Edge feature array
        """
        logger.info(f"Extracting edge features from {len(X)} images")
        from scipy import ndimage
        
        edge_features = []
        
        for img in X:
            # Compute gradients using Sobel
            sx = ndimage.sobel(img, axis=0)
            sy = ndimage.sobel(img, axis=1)
            
            # Compute edge magnitude
            magnitude = np.sqrt(sx**2 + sy**2)
            
            # Extract features from edge map
            features = np.concatenate([
                [magnitude.mean()],        # Mean edge intensity
                [magnitude.std()],         # Std dev of edges
                [np.max(magnitude)],       # Max edge intensity
                magnitude.flatten()[:100]  # First 100 flattened pixels
            ])
            
            edge_features.append(features)
        
        edge_features = np.array(edge_features)
        logger.info(f"Edge feature shape: {edge_features.shape}")
        
        if normalize:
            logger.info("Normalizing edge features")
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            edge_features = scaler.fit_transform(edge_features)
        
        return edge_features
    
    def extract_color_histogram(self, X, bins=32):
        """
        Extract color histogram features (for RGB images)
        
        Args:
            X: Image array (N, H, W, 3) - RGB images
            bins: Number of histogram bins per channel
            
        Returns:
            Histogram feature array (N, bins*3)
        """
        logger.info(f"Extracting color histogram from {len(X)} RGB images")
        
        histogram_features = []
        
        for img in X:
            # Normalize image to [0, 1]
            if img.max() > 1:
                img = img / 255.0
            
            # Extract histogram for each channel
            hist_r = np.histogram(img[:,:,0], bins=bins)[0]
            hist_g = np.histogram(img[:,:,1], bins=bins)[0]
            hist_b = np.histogram(img[:,:,2], bins=bins)[0]
            
            # Concatenate histograms
            features = np.concatenate([hist_r, hist_g, hist_b])
            histogram_features.append(features)
        
        histogram_features = np.array(histogram_features)
        logger.info(f"Histogram feature shape: {histogram_features.shape}")
        
        return histogram_features


if __name__ == "__main__":
    # Test feature extraction
    extractor = FeatureExtractor(img_size=64)
    
    # Create test grayscale images
    X_test = np.random.rand(10, 64, 64)
    
    # Extract HOG features
    hog_feat = extractor.extract_hog_features(X_test)
    print(f"HOG features shape: {hog_feat.shape}")
    
    # Extract pixel features
    pixel_feat = extractor.extract_pixel_features(X_test)
    print(f"Pixel features shape: {pixel_feat.shape}")
