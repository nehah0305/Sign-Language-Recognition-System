"""
Real-time Prediction Module
Real-time sign language recognition using webcam
"""

import cv2
import numpy as np
import keras
from pathlib import Path
import logging
import time
import joblib
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealtimePredictor:
    """Real-time prediction using webcam"""
    
    def __init__(self, model_type='cnn', models_dir='saved_models', img_size=64, class_names=None):
        """
        Initialize realtime predictor
        
        Args:
            model_type: 'cnn', 'random_forest', 'svm', or 'knn'
            models_dir: Directory containing saved models
            img_size: Image size for preprocessing
            class_names: List of class names (A-Z)
        """
        self.model_type = model_type
        self.models_dir = Path(models_dir)
        self.img_size = img_size
        self.class_names = class_names or [chr(65 + i) for i in range(26)]
        self.num_classes = len(self.class_names)
        
        self.model = None
        self.feature_extractor = None
        self.preprocessor = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the selected model"""
        logger.info(f"Loading {self.model_type} model for real-time prediction")
        
        if self.model_type.lower() == 'cnn':
            model_path = self.models_dir / 'cnn_model.h5'
            if model_path.exists():
                self.model = keras.models.load_model(str(model_path))
                logger.info(f"Loaded CNN model from {model_path}")
            else:
                logger.warning(f"CNN model not found at {model_path}")
                logger.info("Please train models first using train.py")
        
        elif self.model_type.lower() == 'random_forest':
            model_path = self.models_dir / 'random_forest_model.pkl'
            if model_path.exists():
                self.model = joblib.load(str(model_path))
                logger.info(f"Loaded Random Forest model from {model_path}")
            else:
                logger.warning(f"Random Forest model not found at {model_path}")
        
        elif self.model_type.lower() == 'svm':
            model_path = self.models_dir / 'svm_model.pkl'
            if model_path.exists():
                self.model = joblib.load(str(model_path))
                logger.info(f"Loaded SVM model from {model_path}")
            else:
                logger.warning(f"SVM model not found at {model_path}")
        
        elif self.model_type.lower() == 'knn':
            model_path = self.models_dir / 'knn_model.pkl'
            if model_path.exists():
                self.model = joblib.load(str(model_path))
                logger.info(f"Loaded KNN model from {model_path}")
            else:
                logger.warning(f"KNN model not found at {model_path}")
        
        if self.model is None:
            raise RuntimeError(f"Failed to load {self.model_type} model")
    
    def preprocess_frame(self, frame):
        """
        Preprocess video frame for prediction
        
        Args:
            frame: OpenCV frame (BGR)
            
        Returns:
            Preprocessed image array
        """
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize
        img_resized = cv2.resize(frame_rgb, (self.img_size, self.img_size))
        
        if self.model_type.lower() == 'cnn':
            # For CNN: normalize to [0, 1]
            img_processed = img_resized.astype('float32') / 255.0
            return np.expand_dims(img_processed, axis=0)  # Add batch dimension
        else:
            # For traditional ML: convert to grayscale
            img_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            img_gray = cv2.resize(img_gray, (self.img_size, self.img_size))
            img_normalized = img_gray.astype('float32') / 255.0
            
            # Extract HOG features
            from skimage.feature import hog
            features = hog(
                img_normalized,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                visualize=False,
                transform_sqrt=True,
                feature_vector=True
            )
            
            return np.expand_dims(features, axis=0)  # Add batch dimension
    
    def predict(self, frame):
        """
        Make prediction on frame
        
        Args:
            frame: OpenCV frame
            
        Returns:
            Predicted class index, confidence score
        """
        # Preprocess frame
        if self.model_type.lower() == 'cnn':
            processed = self.preprocess_frame(frame)
            
            # Predict
            predictions = self.model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
        else:
            processed = self.preprocess_frame(frame)
            
            # Predict
            class_idx = self.model.predict(processed)[0]
            
            # Get confidence
            try:
                proba = self.model.predict_proba(processed)
                confidence = proba[0][class_idx]
            except:
                confidence = 0.0
        
        return class_idx, confidence
    
    def run(self, camera_id=0, display_fps=True, min_confidence=0.5):
        """
        Run real-time prediction loop
        
        Args:
            camera_id: Camera device ID
            display_fps: Whether to display FPS
            min_confidence: Minimum confidence threshold
        """
        logger.info(f"Starting real-time prediction with {self.model_type} model")
        logger.info("Press 'q' to quit, 's' to save screenshot")
        
        # Open camera
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error("Failed to open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                logger.error("Failed to read frame")
                break
            
            # Flip frame horizontally (mirror effect)
            frame = cv2.flip(frame, 1)
            
            # Make prediction
            try:
                class_idx, confidence = self.predict(frame)
                predicted_class = self.class_names[class_idx]
                
                # Only display if confidence is above threshold
                if confidence >= min_confidence:
                    color = (0, 255, 0)  # Green
                    text = f"{predicted_class} ({confidence:.2%})"
                else:
                    color = (0, 165, 255)  # Orange
                    text = f"Uncertain ({confidence:.2%})"
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                predicted_class = "ERROR"
                confidence = 0.0
                color = (0, 0, 255)  # Red
                text = "Prediction Error"
            
            # Add text to frame
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, text, (10, 60), font, 1.5, color, 2)
            
            # Add model info
            model_text = f"Model: {self.model_type.upper()}"
            cv2.putText(frame, model_text, (10, 110), font, 0.8, (200, 200, 200), 2)
            
            # Add FPS
            if display_fps:
                frame_count += 1
                elapsed = time.time() - start_time
                if elapsed > 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    start_time = time.time()
                else:
                    fps = 0
                
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(frame, fps_text, (10, frame.shape[0] - 20), font, 0.8, (0, 255, 0), 2)
            
            # Add instructions
            instructions = "Press Q to quit, S to save"
            cv2.putText(frame, instructions, (10, frame.shape[0] - 60), font, 0.6, (200, 200, 200), 1)
            
            # Display frame
            cv2.imshow(f'Real-time Sign Language Recognition - {self.model_type.upper()}', frame)
            
            # Handle key press
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                logger.info("Exiting real-time prediction")
                break
            elif key == ord('s'):
                # Save screenshot
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{self.model_type}_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                logger.info(f"Screenshot saved: {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera released")


class PredictionApp:
    """Simple app for switching between models"""
    
    def __init__(self, models_dir='saved_models', img_size=64):
        """Initialize prediction app"""
        self.models_dir = models_dir
        self.img_size = img_size
        self.class_names = [chr(65 + i) for i in range(26)]
        
        self.predictors = {}
        self._load_predictors()
    
    def _load_predictors(self):
        """Load all available models"""
        model_types = ['cnn', 'random_forest', 'svm', 'knn']
        
        for model_type in model_types:
            try:
                predictor = RealtimePredictor(
                    model_type=model_type,
                    models_dir=self.models_dir,
                    img_size=self.img_size,
                    class_names=self.class_names
                )
                self.predictors[model_type] = predictor
                logger.info(f"Loaded {model_type} predictor")
            except Exception as e:
                logger.warning(f"Failed to load {model_type}: {e}")
    
    def run_interactive(self):
        """Run interactive model selection"""
        logger.info("\n" + "="*50)
        logger.info("Real-time Sign Language Recognition")
        logger.info("="*50)
        
        if not self.predictors:
            logger.error("No models available. Please train models first.")
            return
        
        # Display available models
        logger.info("\nAvailable Models:")
        for i, model_type in enumerate(self.predictors.keys(), 1):
            logger.info(f"  {i}. {model_type.upper()}")
        logger.info(f"  0. Exit")
        
        # User selection
        while True:
            try:
                choice = int(input("\nSelect model (0-4): "))
                
                if choice == 0:
                    logger.info("Exiting")
                    break
                
                model_types = list(self.predictors.keys())
                if 1 <= choice <= len(model_types):
                    selected_model = model_types[choice - 1]
                    logger.info(f"Selected: {selected_model.upper()}")
                    self.predictors[selected_model].run()
                else:
                    logger.warning("Invalid choice. Please try again.")
            except ValueError:
                logger.warning("Invalid input. Please enter a number.")
            except KeyboardInterrupt:
                logger.info("\nExiting")
                break
            except Exception as e:
                logger.error(f"Error: {e}")


if __name__ == "__main__":
    # Run interactive app
    app = PredictionApp(models_dir='saved_models', img_size=64)
    app.run_interactive()
