"""
Random Forest Model Module
Random Forest classifier for sign language recognition
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import logging
import time
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RFModel:
    """Random Forest classifier"""
    
    def __init__(self, num_classes=26, n_estimators=100, max_depth=20, random_state=42):
        """
        Initialize Random Forest model
        
        Args:
            num_classes: Number of classes
            n_estimators: Number of trees in forest
            max_depth: Maximum depth of trees
            random_state: Random seed
        """
        self.num_classes = num_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        
        self.model = None
        self.training_time = 0
        self.is_trained = False
        
    def build_model(self):
        """Build Random Forest classifier"""
        logger.info(f"Building Random Forest classifier")
        logger.info(f"  Number of trees: {self.n_estimators}")
        logger.info(f"  Max depth: {self.max_depth}")
        
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,  # Use all processors
            verbose=1
        )
        
        logger.info("Random Forest model created")
        return self.model
    
    def train(self, X_train, y_train):
        """
        Train the Random Forest model
        
        Args:
            X_train: Training features (N, num_features) - typically HOG or pixel features
            y_train: Training labels (N,) - class indices
        """
        if self.model is None:
            self.build_model()
        
        logger.info(f"Training Random Forest classifier")
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Feature dimension: {X_train.shape[1]}")
        
        # Train model
        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time
        
        # Get training accuracy
        train_pred = self.model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        
        self.is_trained = True
        logger.info(f"Training completed in {self.training_time:.2f} seconds")
        logger.info(f"Training accuracy: {train_acc:.4f}")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            accuracy
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info("Evaluating Random Forest on test set")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        logger.info(f"Test accuracy: {accuracy:.4f}")
        
        return accuracy, y_pred
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Input features (N, num_features)
            
        Returns:
            Predicted class indices (N,)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X: Input features
            
        Returns:
            Prediction probabilities (N, num_classes)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, top_n=20):
        """
        Get feature importance scores
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary with feature indices and importance scores
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[-top_n:][::-1]
        
        logger.info(f"Top {top_n} important features:")
        for i, idx in enumerate(indices):
            logger.info(f"  {i+1}. Feature {idx}: {importances[idx]:.6f}")
        
        return dict(zip(indices, importances[indices]))
    
    def save_model(self, filepath):
        """
        Save model to file
        
        Args:
            filepath: Path to save model (.pkl format)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Saving Random Forest model to {filepath}")
        joblib.dump(self.model, filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        logger.info(f"Loading Random Forest model from {filepath}")
        self.model = joblib.load(filepath)
        self.is_trained = True


if __name__ == "__main__":
    # Test Random Forest model
    X_train = np.random.rand(100, 50)  # 100 samples, 50 features
    y_train = np.random.randint(0, 26, 100)
    X_test = np.random.rand(20, 50)
    y_test = np.random.randint(0, 26, 20)
    
    rf = RFModel(num_classes=26)
    rf.build_model()
    rf.train(X_train, y_train)
    acc, preds = rf.evaluate(X_test, y_test)
    print(f"Test accuracy: {acc:.4f}")
