"""
CNN Model Module
Convolutional Neural Network for sign language classification
"""

import numpy as np
import keras
from keras import layers, models
from keras.callbacks import EarlyStopping
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CNNModel:
    """Convolutional Neural Network for image classification"""
    
    def __init__(self, input_shape=(64, 64, 3), num_classes=26):
        """
        Initialize CNN model
        
        Args:
            input_shape: Input image shape (H, W, C)
            num_classes: Number of classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.training_time = 0
        
    def build_model(self, model_type='standard'):
        """
        Build CNN architecture
        
        Args:
            model_type: 'standard', 'deep', or 'mobile'
            
        Returns:
            Compiled Keras model
        """
        logger.info(f"Building {model_type} CNN model")
        
        if model_type == 'standard':
            self.model = self._build_standard_cnn()
        elif model_type == 'deep':
            self.model = self._build_deep_cnn()
        elif model_type == 'mobile':
            self.model = self._build_mobile_cnn()
        else:
            logger.warning(f"Unknown model type: {model_type}, using standard")
            self.model = self._build_standard_cnn()
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Model compiled. Total parameters: {self.model.count_params()}")
        return self.model
    
    def _build_standard_cnn(self):
        """Build standard CNN architecture"""
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("Standard CNN architecture created")
        return model
    
    def _build_deep_cnn(self):
        """Build deeper CNN architecture"""
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("Deep CNN architecture created")
        return model
    
    def _build_mobile_cnn(self):
        """Build lightweight mobile-friendly CNN"""
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
            # Depthwise separable convolutions (lightweight)
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.DepthwiseConv2D((3, 3), padding='same', activation='relu'),
            layers.Conv2D(64, (1, 1), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.DepthwiseConv2D((3, 3), padding='same', activation='relu'),
            layers.Conv2D(128, (1, 1), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("Mobile CNN architecture created")
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the CNN model
        
        Args:
            X_train: Training images (normalized [0, 1])
            y_train: Training labels (one-hot encoded)
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first")
        
        logger.info(f"Training CNN model for {epochs} epochs")
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Validation set size: {len(X_val)}")
        
        # Early stopping callback
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        start_time = time.time()
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1
        )
        self.training_time = time.time() - start_time
        
        logger.info(f"Training completed in {self.training_time:.2f} seconds")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test images
            y_test: Test labels (one-hot encoded)
            
        Returns:
            loss, accuracy
        """
        logger.info("Evaluating model on test set")
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        logger.info(f"Test accuracy: {accuracy:.4f}")
        return loss, accuracy
    
    def predict(self, X):
        """
        Make predictions on images
        
        Args:
            X: Input images
            
        Returns:
            Predicted class indices
        """
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X: Input images
            
        Returns:
            Prediction probabilities (N, num_classes)
        """
        return self.model.predict(X, verbose=0)
    
    def get_model_summary(self):
        """Get model architecture summary"""
        if self.model is None:
            logger.warning("Model not built yet")
            return None
        
        self.model.summary()
    
    def save_model(self, filepath):
        """
        Save model to file
        
        Args:
            filepath: Path to save model (.h5 format)
        """
        if self.model is None:
            raise ValueError("Model not built")
        
        logger.info(f"Saving model to {filepath}")
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        logger.info(f"Loading model from {filepath}")
        self.model = keras.models.load_model(filepath)


if __name__ == "__main__":
    # Test CNN model
    cnn = CNNModel(input_shape=(64, 64, 3), num_classes=26)
    cnn.build_model('standard')
    cnn.get_model_summary()
