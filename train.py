"""
Training Pipeline
Complete training pipeline for all three models
"""

import os
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from keras.utils import to_categorical
import logging

from dataset_loader import DatasetLoader, create_synthetic_dataset
from preprocessing import Preprocessor
from feature_extraction import FeatureExtractor
from models.cnn_model import CNNModel
from models.transfer_learning_cnn import TransferLearningCNNModel
from models.rf_model import RFModel
from models.svm_model import SVMModel, KNNModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Complete training pipeline for all models"""
    
    def __init__(self, data_dir='data', output_dir='saved_models', img_size=64):
        """
        Initialize training pipeline
        
        Args:
            data_dir: Directory containing dataset
            output_dir: Directory to save models
            img_size: Image size for preprocessing
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.img_size = img_size
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        self.X_train_orig = None
        self.y_train = None
        self.X_test_orig = None
        self.y_test = None
        self.class_names = None
        self.num_classes = 0
        
        # Preprocessed data for different models
        self.X_train_cnn = None
        self.X_test_cnn = None
        self.y_train_cnn = None
        self.y_test_cnn = None
        
        self.X_train_ml = None
        self.X_test_ml = None
        
        self.X_train_hog = None
        self.X_test_hog = None
        
        # Models
        self.cnn_model = None
        self.rf_model = None
        self.svm_model = None
        self.knn_model = None
        
        # Results
        self.results = {}
    
    def load_data(self, use_synthetic=False, train_dir=None, test_dir=None):
        """
        Load dataset
        
        Args:
            use_synthetic: Whether to use synthetic data
            train_dir: Path to training directory
            test_dir: Path to test directory
        """
        logger.info("="*50)
        logger.info("STEP 1: Loading Dataset")
        logger.info("="*50)
        
        if use_synthetic:
            logger.info("Creating synthetic dataset for testing")
            X, y, class_names = create_synthetic_dataset(
                num_samples=1000,
                num_classes=26,
                img_size=self.img_size
            )
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            if train_dir is None:
                raise ValueError("train_dir must be provided when use_synthetic=False")
            
            loader = DatasetLoader(data_dir=self.data_dir, img_size=self.img_size)
            X_train, y_train, X_test, y_test, class_names = loader.load_dataset_from_directory(
                train_dir, test_dir
            )
        
        self.X_train_orig = X_train
        self.y_train = y_train
        self.X_test_orig = X_test
        self.y_test = y_test
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        logger.info(f"Dataset loaded successfully!")
        logger.info(f"Classes: {self.class_names}")
        logger.info(f"Number of classes: {self.num_classes}")
    
    def preprocess_for_cnn(self, apply_augmentation=True):
        """
        Preprocess data for CNN
        
        Args:
            apply_augmentation: Whether to apply data augmentation
        """
        logger.info("="*50)
        logger.info("STEP 2A: Preprocessing for CNN")
        logger.info("="*50)
        
        preprocessor = Preprocessor(img_size=self.img_size)
        
        # Preprocess and augment
        self.X_train_cnn, self.X_test_cnn = preprocessor.preprocess_for_cnn(
            self.X_train_orig, self.X_test_orig, apply_augmentation=apply_augmentation
        )

        if apply_augmentation:
            if len(self.X_train_cnn) % len(self.y_train) != 0:
                raise ValueError(
                    "Augmented CNN training images must be an integer multiple of the original labels"
                )
            repeat_factor = len(self.X_train_cnn) // len(self.y_train)
            y_train_expanded = np.repeat(self.y_train, repeat_factor)
        else:
            y_train_expanded = self.y_train
        
        # One-hot encode labels
        self.y_train_cnn = to_categorical(y_train_expanded, num_classes=self.num_classes)
        self.y_test_cnn = to_categorical(self.y_test, num_classes=self.num_classes)
        
        logger.info(f"CNN preprocessing completed!")
        logger.info(f"X_train shape: {self.X_train_cnn.shape}")
        logger.info(f"X_test shape: {self.X_test_cnn.shape}")
    
    def preprocess_for_ml(self):
        """Preprocess data for Traditional ML models"""
        logger.info("="*50)
        logger.info("STEP 2B: Preprocessing for Traditional ML")
        logger.info("="*50)
        
        preprocessor = Preprocessor(img_size=self.img_size)
        
        # Preprocess for ML (grayscale + normalize)
        X_train_ml, X_test_ml = preprocessor.preprocess_for_traditional_ml(
            self.X_train_orig, self.X_test_orig
        )
        
        self.X_train_ml = X_train_ml
        self.X_test_ml = X_test_ml
        
        logger.info(f"ML preprocessing completed!")
    
    def extract_features(self, feature_type='hog'):
        """
        Extract features for traditional ML models
        
        Args:
            feature_type: 'hog', 'pixel', or 'edge'
        """
        logger.info("="*50)
        logger.info(f"STEP 3: Extracting {feature_type.upper()} Features")
        logger.info("="*50)
        
        if self.X_train_ml is None or self.X_test_ml is None:
            self.preprocess_for_ml()
        
        extractor = FeatureExtractor(img_size=self.img_size)
        
        if feature_type == 'hog':
            self.X_train_hog = extractor.extract_hog_features(self.X_train_ml)
            self.X_test_hog = extractor.extract_hog_features(self.X_test_ml)
        elif feature_type == 'pixel':
            self.X_train_hog = extractor.extract_pixel_features(self.X_train_ml)
            self.X_test_hog = extractor.extract_pixel_features(self.X_test_ml)
        elif feature_type == 'edge':
            self.X_train_hog = extractor.extract_edge_features(self.X_train_ml)
            self.X_test_hog = extractor.extract_edge_features(self.X_test_ml)
        else:
            logger.warning(f"Unknown feature type: {feature_type}, using HOG")
            self.X_train_hog = extractor.extract_hog_features(self.X_train_ml)
            self.X_test_hog = extractor.extract_hog_features(self.X_test_ml)
        
        logger.info(f"Feature extraction completed!")
        logger.info(f"Feature shape: {self.X_train_hog.shape}")
    
    def train_cnn(self, model_type='standard', epochs=50, batch_size=32):
        """
        Train CNN model
        
        Args:
            model_type: 'standard', 'deep', or 'mobile'
            epochs: Number of epochs
            batch_size: Batch size
        """
        logger.info("="*50)
        logger.info("STEP 4A: Training CNN Model")
        logger.info("="*50)
        
        if self.X_train_cnn is None:
            self.preprocess_for_cnn()
        
        # Create and train model
        self.cnn_model = CNNModel(
            input_shape=(self.img_size, self.img_size, 3),
            num_classes=self.num_classes
        )
        self.cnn_model.build_model(model_type)
        
        # Split training data into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_cnn, self.y_train_cnn,
            test_size=0.2, random_state=42
        )
        
        # Train
        self.cnn_model.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
        
        # Evaluate
        loss, accuracy = self.cnn_model.evaluate(self.X_test_cnn, self.y_test_cnn)
        y_pred = self.cnn_model.predict(self.X_test_cnn)
        
        self.results['CNN'] = {
            'accuracy': accuracy,
            'loss': loss,
            'training_time': self.cnn_model.training_time,
            'predictions': y_pred,
            'model': self.cnn_model
        }
        
        logger.info(f"CNN training completed! Test Accuracy: {accuracy:.4f}")
        
        # Save model
        cnn_path = os.path.join(self.output_dir, 'cnn_model.h5')
        self.cnn_model.save_model(cnn_path)
        logger.info(f"CNN model saved to {cnn_path}")
    
    def train_transfer_learning_cnn(self, epochs=50, batch_size=32, freeze_backbone=True):
        """
        Train Transfer Learning CNN model using MobileNetV2
        
        Args:
            epochs: Number of epochs
            batch_size: Batch size
            freeze_backbone: Whether to freeze pre-trained weights
        """
        logger.info("="*50)
        logger.info("STEP 4A (Alternative): Training Transfer Learning CNN Model")
        logger.info("="*50)
        
        if self.X_train_cnn is None:
            self.preprocess_for_cnn()
        
        # Create and train model
        self.tl_cnn_model = TransferLearningCNNModel(
            input_shape=(self.img_size, self.img_size, 3),
            num_classes=self.num_classes
        )
        self.tl_cnn_model.build_model(freeze_backbone=freeze_backbone)
        
        # Split training data into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_cnn, self.y_train_cnn,
            test_size=0.2, random_state=42
        )
        
        # Train
        self.tl_cnn_model.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
        
        # Evaluate
        loss, accuracy = self.tl_cnn_model.evaluate(self.X_test_cnn, self.y_test_cnn)
        y_pred = self.tl_cnn_model.predict(self.X_test_cnn)
        
        self.results['Transfer Learning CNN'] = {
            'accuracy': accuracy,
            'loss': loss,
            'training_time': self.tl_cnn_model.training_time,
            'predictions': y_pred,
            'model': self.tl_cnn_model
        }
        
        logger.info(f"Transfer Learning CNN training completed! Test Accuracy: {accuracy:.4f}")
        
        # Save model
        tl_cnn_path = os.path.join(self.output_dir, 'transfer_learning_cnn_model.h5')
        self.tl_cnn_model.save_model(tl_cnn_path)
        logger.info(f"Transfer Learning CNN model saved to {tl_cnn_path}")
    
    def train_random_forest(self, n_estimators=100, max_depth=20, feature_type='hog'):
        """
        Train Random Forest model
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            feature_type: Feature type to use
        """
        logger.info("="*50)
        logger.info("STEP 4B: Training Random Forest Model")
        logger.info("="*50)
        
        if self.X_train_hog is None:
            self.extract_features(feature_type)
        
        # Create and train model
        self.rf_model = RFModel(
            num_classes=self.num_classes,
            n_estimators=n_estimators,
            max_depth=max_depth
        )
        self.rf_model.build_model()
        self.rf_model.train(self.X_train_hog, self.y_train)
        
        # Evaluate
        accuracy, y_pred = self.rf_model.evaluate(self.X_test_hog, self.y_test)
        
        self.results['Random Forest'] = {
            'accuracy': accuracy,
            'training_time': self.rf_model.training_time,
            'predictions': y_pred,
            'model': self.rf_model
        }
        
        logger.info(f"Random Forest training completed! Test Accuracy: {accuracy:.4f}")
        
        # Save model
        rf_path = os.path.join(self.output_dir, 'random_forest_model.pkl')
        self.rf_model.save_model(rf_path)
        logger.info(f"Random Forest model saved to {rf_path}")
    
    def train_svm(self, kernel='rbf', C=1.0, feature_type='hog'):
        """
        Train SVM model
        
        Args:
            kernel: SVM kernel type
            C: Regularization parameter
            feature_type: Feature type to use
        """
        logger.info("="*50)
        logger.info("STEP 4C: Training SVM Model")
        logger.info("="*50)
        
        if self.X_train_hog is None:
            self.extract_features(feature_type)
        
        # Create and train model
        self.svm_model = SVMModel(
            num_classes=self.num_classes,
            kernel=kernel,
            C=C
        )
        self.svm_model.build_model()
        self.svm_model.train(self.X_train_hog, self.y_train)
        
        # Evaluate
        accuracy, y_pred = self.svm_model.evaluate(self.X_test_hog, self.y_test)
        
        self.results['SVM'] = {
            'accuracy': accuracy,
            'training_time': self.svm_model.training_time,
            'predictions': y_pred,
            'model': self.svm_model
        }
        
        logger.info(f"SVM training completed! Test Accuracy: {accuracy:.4f}")
        
        # Save model
        svm_path = os.path.join(self.output_dir, 'svm_model.pkl')
        self.svm_model.save_model(svm_path)
        logger.info(f"SVM model saved to {svm_path}")
    
    def train_knn(self, n_neighbors=5, feature_type='hog'):
        """
        Train KNN model
        
        Args:
            n_neighbors: Number of neighbors
            feature_type: Feature type to use
        """
        logger.info("="*50)
        logger.info("STEP 4D: Training KNN Model")
        logger.info("="*50)
        
        if self.X_train_hog is None:
            self.extract_features(feature_type)
        
        # Create and train model
        self.knn_model = KNNModel(
            num_classes=self.num_classes,
            n_neighbors=n_neighbors
        )
        self.knn_model.build_model()
        self.knn_model.train(self.X_train_hog, self.y_train)
        
        # Evaluate
        accuracy, y_pred = self.knn_model.evaluate(self.X_test_hog, self.y_test)
        
        self.results['KNN'] = {
            'accuracy': accuracy,
            'training_time': self.knn_model.training_time,
            'predictions': y_pred,
            'model': self.knn_model
        }
        
        logger.info(f"KNN training completed! Test Accuracy: {accuracy:.4f}")
        
        # Save model
        knn_path = os.path.join(self.output_dir, 'knn_model.pkl')
        self.knn_model.save_model(knn_path)
        logger.info(f"KNN model saved to {knn_path}")
    
    def get_results_summary(self):
        """Get training results summary"""
        logger.info("="*50)
        logger.info("TRAINING RESULTS SUMMARY")
        logger.info("="*50)
        
        for model_name, metrics in self.results.items():
            logger.info(f"\n{model_name}:")
            logger.info(f"  Test Accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
            logger.info(f"  Training Time: {metrics.get('training_time', 'N/A'):.2f}s")
        
        return self.results


if __name__ == "__main__":
    # Example usage
    pipeline = TrainingPipeline(
        data_dir='data',
        output_dir='saved_models',
        img_size=64
    )
    
    # Load synthetic data for testing
    pipeline.load_data(use_synthetic=True)
    
    # Preprocess
    pipeline.preprocess_for_cnn()
    pipeline.extract_features(feature_type='hog')
    
    # Train models
    pipeline.train_cnn(epochs=5, batch_size=32)  # Quick training for testing
    pipeline.train_random_forest()
    pipeline.train_svm()
    pipeline.train_knn()
    
    # Get results
    results = pipeline.get_results_summary()
