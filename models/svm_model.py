"""
SVM/KNN Model Module
Support Vector Machine and K-Nearest Neighbors for sign language recognition
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import logging
import time
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SVMModel:
    """Support Vector Machine classifier"""
    
    def __init__(self, num_classes=26, kernel='rbf', C=1.0, gamma='scale', random_state=42):
        """
        Initialize SVM model
        
        Args:
            num_classes: Number of classes
            kernel: SVM kernel type ('linear', 'rbf', 'poly', 'sigmoid')
            C: Regularization parameter
            gamma: Kernel coefficient
            random_state: Random seed
        """
        self.num_classes = num_classes
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        
        self.model = None
        self.training_time = 0
        self.is_trained = False
        
    def build_model(self):
        """Build SVM classifier"""
        logger.info(f"Building SVM classifier")
        logger.info(f"  Kernel: {self.kernel}")
        logger.info(f"  C: {self.C}")
        logger.info(f"  Gamma: {self.gamma}")
        
        self.model = SVC(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma,
            random_state=self.random_state,
            probability=True,
            verbose=False
        )
        
        logger.info("SVM model created")
        return self.model
    
    def train(self, X_train, y_train):
        """
        Train the SVM model
        
        Args:
            X_train: Training features (N, num_features)
            y_train: Training labels (N,) - class indices
        """
        if self.model is None:
            self.build_model()
        
        logger.info(f"Training SVM classifier")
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
            accuracy, predictions
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info("Evaluating SVM on test set")
        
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
    
    def save_model(self, filepath):
        """
        Save model to file
        
        Args:
            filepath: Path to save model (.pkl format)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Saving SVM model to {filepath}")
        joblib.dump(self.model, filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        logger.info(f"Loading SVM model from {filepath}")
        self.model = joblib.load(filepath)
        self.is_trained = True


class KNNModel:
    """K-Nearest Neighbors classifier"""
    
    def __init__(self, num_classes=26, n_neighbors=5):
        """
        Initialize KNN model
        
        Args:
            num_classes: Number of classes
            n_neighbors: Number of neighbors to use
        """
        self.num_classes = num_classes
        self.n_neighbors = n_neighbors
        
        self.model = None
        self.training_time = 0
        self.is_trained = False
        
    def build_model(self):
        """Build KNN classifier"""
        logger.info(f"Building KNN classifier")
        logger.info(f"  Number of neighbors: {self.n_neighbors}")
        
        self.model = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            n_jobs=-1,
            weights='distance'  # Use distance-weighted voting
        )
        
        logger.info("KNN model created")
        return self.model
    
    def train(self, X_train, y_train):
        """
        Train the KNN model
        
        For KNN, "training" just stores the data
        
        Args:
            X_train: Training features (N, num_features)
            y_train: Training labels (N,)
        """
        if self.model is None:
            self.build_model()
        
        logger.info(f"Training KNN classifier")
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Feature dimension: {X_train.shape[1]}")
        
        # Train model (for KNN, this just stores the data)
        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time
        
        self.is_trained = True
        logger.info(f"Training completed in {self.training_time:.2f} seconds")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            accuracy, predictions
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info("Evaluating KNN on test set")
        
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
        
        # KNeighborsClassifier doesn't have predict_proba, so we approximate it
        neighbors_dist, neighbors_idx = self.model.kneighbors(X)
        
        # Convert distances to probabilities (inverse distance weighting)
        proba = np.zeros((len(X), self.num_classes))
        for i in range(len(X)):
            for j, (dist, idx) in enumerate(zip(neighbors_dist[i], neighbors_idx[i])):
                label = self.model._fit_X[idx]
                weight = 1 / (dist + 1e-10)  # Inverse distance
                # Note: This is a simplified approximation
        
        # Use simpler approach: convert distance to confidence
        proba = np.zeros((len(X), self.num_classes))
        for i in range(len(X)):
            preds = self.predict(X[i:i+1])[0]
            proba[i, preds] = 1.0
        
        return proba
    
    def save_model(self, filepath):
        """
        Save model to file
        
        Args:
            filepath: Path to save model (.pkl format)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Saving KNN model to {filepath}")
        joblib.dump(self.model, filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        logger.info(f"Loading KNN model from {filepath}")
        self.model = joblib.load(filepath)
        self.is_trained = True


if __name__ == "__main__":
    # Test SVM and KNN models
    X_train = np.random.rand(100, 50)
    y_train = np.random.randint(0, 26, 100)
    X_test = np.random.rand(20, 50)
    y_test = np.random.randint(0, 26, 20)
    
    # Test SVM
    svm = SVMModel(kernel='rbf', C=1.0)
    svm.build_model()
    svm.train(X_train, y_train)
    acc_svm, _ = svm.evaluate(X_test, y_test)
    print(f"SVM test accuracy: {acc_svm:.4f}")
    
    # Test KNN
    knn = KNNModel(n_neighbors=5)
    knn.build_model()
    knn.train(X_train, y_train)
    acc_knn, _ = knn.evaluate(X_test, y_test)
    print(f"KNN test accuracy: {acc_knn:.4f}")
