"""
Transfer Learning CNN Model using MobileNetV2
Uses a pre-trained model for much better accuracy with limited data
"""

import numpy as np
import keras
from keras import layers, models
from keras.applications import MobileNetV2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransferLearningCNNModel:
    """Transfer Learning CNN using MobileNetV2 for sign language classification"""
    
    def __init__(self, input_shape=(64, 64, 3), num_classes=26):
        """
        Initialize Transfer Learning CNN model
        
        Args:
            input_shape: Input image shape (H, W, C)
            num_classes: Number of classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.training_time = 0
        
    def build_model(self, freeze_backbone=True):
        """
        Build Transfer Learning model using MobileNetV2
        
        Args:
            freeze_backbone: Whether to freeze pre-trained weights initially
            
        Returns:
            Compiled Keras model
        """
        logger.info("Building Transfer Learning CNN model with MobileNetV2")
        
        # Load pre-trained MobileNetV2 (trained on ImageNet)
        base_model = MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze backbone weights
        if freeze_backbone:
            base_model.trainable = False
            logger.info("Backbone weights frozen")
        else:
            base_model.trainable = True
            logger.info("Backbone weights trainable")
        
        # Build model with custom head.
        # Use on-the-fly augmentation to improve generalization without large memory overhead.
        data_augmentation = keras.Sequential([
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.08, 0.08),
        ], name="data_augmentation")

        inputs = layers.Input(shape=self.input_shape)
        x = data_augmentation(inputs)
        # Convert normalized [0, 1] inputs to MobileNetV2 expected [-1, 1] range.
        x = layers.Rescaling(2.0, offset=-1.0)(x)
        x = base_model(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = models.Model(inputs=inputs, outputs=outputs)
        
        # Compile with lower learning rate for transfer learning
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0003),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=['accuracy']
        )
        
        self.model = model
        logger.info(f"Transfer Learning model compiled. Total parameters: {self.model.count_params()}")
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the Transfer Learning model
        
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
        
        logger.info(f"Training Transfer Learning CNN for {epochs} epochs")
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Validation set size: {len(X_val)}")
        
        # Early stopping callback
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        )
        
        # Train model
        start_time = time.time()
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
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
        logger.info("Evaluating Transfer Learning model on test set")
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
    
    def save_model(self, filepath):
        """
        Save model to file
        
        Args:
            filepath: Path to save model (.h5 format)
        """
        if self.model is None:
            raise ValueError("Model not built")
        
        logger.info(f"Saving Transfer Learning model to {filepath}")
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        logger.info(f"Loading Transfer Learning model from {filepath}")
        self.model = keras.models.load_model(filepath)


if __name__ == "__main__":
    # Test Transfer Learning model
    tl_cnn = TransferLearningCNNModel(input_shape=(64, 64, 3), num_classes=26)
    tl_cnn.build_model(freeze_backbone=True)
    print("Transfer Learning CNN model built successfully!")
