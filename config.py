"""
Main Configuration File
Central place to adjust all parameters
"""

# Dataset Configuration
DATASET_CONFIG = {
    'img_size': 64,                          # Image size for preprocessing (64x64)
    'data_dir': 'data',                      # Directory containing dataset
    'use_synthetic_data': False,             # Set to True for testing without real dataset
    'train_dir': 'data/asl_archive_dataset', # New archive dataset with 29 classes (A-Z + del, nothing, space)
    'test_dir': 'data/asl_archive_dataset',  # Same root; loader resolves train/test automatically
}

# Preprocessing Configuration
PREPROCESSING_CONFIG = {
    'normalize_range': (0, 1),               # Normalize pixel values to [0, 1]
    'apply_augmentation': False,             # Disabled for the large archive dataset to avoid memory exhaustion
    'augmentation_factor': 1,                # Disabled for large dataset (69,600 images enough without augmentation)
    'augmentation_params': {
        'rotation_range': 20,
        'width_shift_range': 0.2,
        'height_shift_range': 0.2,
        'shear_range': 0.2,
        'zoom_range': 0.2,
        'horizontal_flip': False,  # Don't flip (changes sign meaning)
    }
}

# Feature Extraction Configuration
FEATURE_EXTRACTION_CONFIG = {
    'hog_orientations': 9,                   # HOG: number of orientation bins
    'hog_pixels_per_cell': (8, 8),           # HOG: pixels per cell
    'hog_cells_per_block': (2, 2),           # HOG: cells per block
    'feature_type': 'hog',                   # 'hog', 'pixel', 'edge', or 'histogram'
}

# CNN Configuration
CNN_CONFIG = {
    'model_type': 'standard',                # 'standard', 'deep', or 'mobile'
    'input_shape': (64, 64, 3),              # (height, width, channels)
    'num_classes': 29,                       # A-Z + del, nothing, space
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'early_stopping_patience': 10,
    'validation_split': 0.2,
}

# Transfer Learning CNN Configuration (MobileNetV2)
TRANSFER_LEARNING_CONFIG = {
    'input_shape': (64, 64, 3),              # (height, width, channels)
    'num_classes': 29,                       # A-Z + del, nothing, space
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'freeze_backbone': True,                 # Freeze pre-trained weights initially
    'early_stopping_patience': 15,
    'validation_split': 0.2,
}

# Random Forest Configuration
RF_CONFIG = {
    'n_estimators': 100,                     # Number of trees
    'max_depth': 20,                         # Maximum tree depth
    'random_state': 42,
}

# SVM Configuration
SVM_CONFIG = {
    'kernel': 'linear',                      # 'linear', 'rbf', 'poly', 'sigmoid'
    'C': 1.0,                                # Regularization parameter
    'gamma': 'scale',                        # Kernel coefficient
    'random_state': 42,
}

# KNN Configuration
KNN_CONFIG = {
    'n_neighbors': 5,                        # Number of neighbors
}

# Training Configuration
TRAINING_CONFIG = {
    'output_dir': 'saved_models',            # Directory to save trained models
    'train_cnn': False,                      # Train CNN model
    'train_transfer_learning_cnn': True,     # Train Transfer Learning CNN (better with limited data!)
    'train_rf': True,                        # Train Random Forest
    'train_svm': True,                       # Train SVM to keep three production algorithms ready
    'train_knn': False,                      # Skip slow secondary models on the full archive dataset
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    'output_dir': 'outputs',                 # Directory to save visualizations
    'plot_confusion_matrix': True,
    'plot_training_history': True,
    'plot_accuracy_comparison': True,
    'plot_metrics_comparison': True,
    'plot_training_time': True,
}

# Real-time Prediction Configuration
REALTIME_CONFIG = {
    'camera_id': 0,                          # Camera device ID
    'display_fps': True,                     # Show FPS counter
    'min_confidence': 0.5,                   # Minimum confidence threshold
    'frame_width': 640,
    'frame_height': 480,
    'target_fps': 30,
}

# Streamlit Configuration
STREAMLIT_CONFIG = {
    'page_title': 'Sign Language Recognition',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
}


if __name__ == "__main__":
    print("Sign Language Recognition System - Configuration")
    print("="*50)
    print(f"Image Size: {DATASET_CONFIG['img_size']}x{DATASET_CONFIG['img_size']}")
    print(f"Dataset Directory: {DATASET_CONFIG['data_dir']}")
    print(f"Use Synthetic Data: {DATASET_CONFIG['use_synthetic_data']}")
    print(f"CNN Model Type: {CNN_CONFIG['model_type']}")
    print(f"RF Estimators: {RF_CONFIG['n_estimators']}")
    print(f"SVM Kernel: {SVM_CONFIG['kernel']}")
    print(f"KNN Neighbors: {KNN_CONFIG['n_neighbors']}")
