"""
Test Script and Examples
Demonstrates how to use all components of the system
"""

import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_dataset_loader():
    """Test dataset loading functionality"""
    logger.info("\n" + "="*60)
    logger.info("TEST 1: Dataset Loader")
    logger.info("="*60)
    
    from dataset_loader import DatasetLoader, create_synthetic_dataset
    
    # Create synthetic dataset
    logger.info("Creating synthetic dataset...")
    X, y, class_names = create_synthetic_dataset(100, 26, 64)
    logger.info(f"✅ Dataset created: {X.shape[0]} samples, {len(class_names)} classes")
    logger.info(f"   Image shape: {X.shape[1:]}")
    logger.info(f"   Classes: {class_names}")
    
    return X, y, class_names


def test_preprocessing(X, y):
    """Test preprocessing functionality"""
    logger.info("\n" + "="*60)
    logger.info("TEST 2: Preprocessing")
    logger.info("="*60)
    
    from preprocessing import Preprocessor
    from sklearn.model_selection import train_test_split
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    preprocessor = Preprocessor(img_size=64)
    
    # Test normalization
    logger.info("Testing normalization...")
    X_norm = preprocessor.normalize(X_train)
    logger.info(f"✅ Normalized: range [{X_norm.min():.3f}, {X_norm.max():.3f}]")
    
    # Test grayscale
    logger.info("Testing grayscale conversion...")
    X_gray = preprocessor.grayscale(X_train)
    logger.info(f"✅ Grayscale: shape {X_gray.shape}")
    
    # Test CNN preprocessing
    logger.info("Testing CNN preprocessing...")
    X_train_cnn, X_test_cnn = preprocessor.preprocess_for_cnn(
        X_train, X_test, apply_augmentation=False
    )
    logger.info(f"✅ CNN preprocessing: train {X_train_cnn.shape}, test {X_test_cnn.shape}")
    
    # Test ML preprocessing
    logger.info("Testing ML preprocessing...")
    X_train_ml, X_test_ml = preprocessor.preprocess_for_traditional_ml(
        X_train, X_test
    )
    logger.info(f"✅ ML preprocessing: train {X_train_ml.shape}, test {X_test_ml.shape}")
    
    return X_train, X_test, X_train_cnn, X_test_cnn, X_train_ml, X_test_ml, y_train, y_test


def test_feature_extraction(X_train_ml, X_test_ml):
    """Test feature extraction"""
    logger.info("\n" + "="*60)
    logger.info("TEST 3: Feature Extraction")
    logger.info("="*60)
    
    from feature_extraction import FeatureExtractor
    
    extractor = FeatureExtractor(img_size=64)
    
    # Test HOG
    logger.info("Extracting HOG features...")
    X_train_hog = extractor.extract_hog_features(X_train_ml)
    logger.info(f"✅ HOG features: shape {X_train_hog.shape}")
    
    # Test pixel features
    logger.info("Extracting pixel features...")
    X_train_pixel = extractor.extract_pixel_features(X_train_ml)
    logger.info(f"✅ Pixel features: shape {X_train_pixel.shape}")
    
    # Test edge features
    logger.info("Extracting edge features...")
    X_train_edge = extractor.extract_edge_features(X_train_ml)
    logger.info(f"✅ Edge features: shape {X_train_edge.shape}")
    
    return X_train_hog


def test_random_forest(X_train_hog, X_test_ml, y_train, y_test):
    """Test Random Forest model"""
    logger.info("\n" + "="*60)
    logger.info("TEST 4: Random Forest Model")
    logger.info("="*60)
    
    from models.rf_model import RFModel
    from feature_extraction import FeatureExtractor
    
    extractor = FeatureExtractor()
    X_test_hog = extractor.extract_hog_features(X_test_ml)
    
    # Create and train
    logger.info("Building Random Forest...")
    rf = RFModel(num_classes=26, n_estimators=10, max_depth=10)
    rf.build_model()
    
    logger.info("Training Random Forest...")
    rf.train(X_train_hog, y_train)
    
    # Evaluate
    logger.info("Evaluating Random Forest...")
    accuracy, predictions = rf.evaluate(X_test_hog, y_test)
    logger.info(f"✅ Random Forest - Accuracy: {accuracy:.4f}")
    
    return accuracy


def test_svm(X_train_hog, X_test_ml, y_train, y_test):
    """Test SVM model"""
    logger.info("\n" + "="*60)
    logger.info("TEST 5: SVM Model")
    logger.info("="*60)
    
    from models.svm_model import SVMModel
    from feature_extraction import FeatureExtractor
    
    extractor = FeatureExtractor()
    X_test_hog = extractor.extract_hog_features(X_test_ml)
    
    # Create and train (small dataset for speed)
    logger.info("Building SVM...")
    svm = SVMModel(num_classes=26, kernel='rbf', C=0.1)
    svm.build_model()
    
    logger.info("Training SVM...")
    svm.train(X_train_hog[:50], y_train[:50])  # Use subset for speed
    
    # Evaluate
    logger.info("Evaluating SVM...")
    accuracy, predictions = svm.evaluate(X_test_hog[:20], y_test[:20])
    logger.info(f"✅ SVM - Accuracy: {accuracy:.4f}")
    
    return accuracy


def test_knn(X_train_hog, X_test_ml, y_train, y_test):
    """Test KNN model"""
    logger.info("\n" + "="*60)
    logger.info("TEST 6: KNN Model")
    logger.info("="*60)
    
    from models.svm_model import KNNModel
    from feature_extraction import FeatureExtractor
    
    extractor = FeatureExtractor()
    X_test_hog = extractor.extract_hog_features(X_test_ml)
    
    # Create and train
    logger.info("Building KNN...")
    knn = KNNModel(num_classes=26, n_neighbors=3)
    knn.build_model()
    
    logger.info("Training KNN...")
    knn.train(X_train_hog, y_train)
    
    # Evaluate
    logger.info("Evaluating KNN...")
    accuracy, predictions = knn.evaluate(X_test_hog, y_test)
    logger.info(f"✅ KNN - Accuracy: {accuracy:.4f}")
    
    return accuracy


def test_cnn(X_train_cnn, X_test_cnn, y_train, y_test):
    """Test CNN model"""
    logger.info("\n" + "="*60)
    logger.info("TEST 7: CNN Model")
    logger.info("="*60)
    
    from models.cnn_model import CNNModel
    from keras.utils import to_categorical
    from sklearn.model_selection import train_test_split
    
    # One-hot encode
    y_train_cnn = to_categorical(y_train, 26)
    y_test_cnn = to_categorical(y_test, 26)
    
    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_cnn, y_train_cnn, test_size=0.2, random_state=42
    )
    
    # Create and build
    logger.info("Building CNN...")
    cnn = CNNModel(input_shape=(64, 64, 3), num_classes=26)
    cnn.build_model('standard')
    
    # Train (just 2 epochs for quick test)
    logger.info("Training CNN...")
    cnn.train(X_train, y_train, X_val, y_val, epochs=2, batch_size=16)
    
    # Evaluate
    logger.info("Evaluating CNN...")
    loss, accuracy = cnn.evaluate(X_test_cnn, y_test_cnn)
    logger.info(f"✅ CNN - Accuracy: {accuracy:.4f}")
    
    return accuracy


def test_evaluation():
    """Test evaluation and visualization"""
    logger.info("\n" + "="*60)
    logger.info("TEST 8: Evaluation and Visualization")
    logger.info("="*60)
    
    from evaluate import ModelEvaluator
    
    # Create dummy predictions
    y_true = np.random.randint(0, 26, 100)
    y_pred = np.random.randint(0, 26, 100)
    
    class_names = [chr(65 + i) for i in range(26)]
    
    evaluator = ModelEvaluator(output_dir='outputs', class_names=class_names)
    
    # Evaluate
    logger.info("Evaluating model...")
    metrics = evaluator.evaluate_model(y_true, y_pred, 'Test Model')
    logger.info(f"✅ Accuracy: {metrics['accuracy']:.4f}")
    
    # Plot
    logger.info("Generating visualizations...")
    evaluator.plot_confusion_matrix(y_true, y_pred, 'Test Model')
    logger.info(f"✅ Confusion matrix saved to outputs/")
    
    return True


def run_all_tests():
    """Run all tests"""
    logger.info("\n" + "="*60)
    logger.info("🧪 RUNNING ALL SYSTEM TESTS")
    logger.info("="*60)
    
    try:
        # Test 1: Dataset loading
        X, y, class_names = test_dataset_loader()
        
        # Test 2: Preprocessing
        X_train, X_test, X_train_cnn, X_test_cnn, X_train_ml, X_test_ml, y_train, y_test = \
            test_preprocessing(X, y)
        
        # Test 3: Feature extraction
        X_train_hog = test_feature_extraction(X_train_ml, X_test_ml)
        
        # Test 4-6: ML Models
        rf_acc = test_random_forest(X_train_hog, X_test_ml, y_train, y_test)
        svm_acc = test_svm(X_train_hog, X_test_ml, y_train, y_test)
        knn_acc = test_knn(X_train_hog, X_test_ml, y_train, y_test)
        
        # Test 7: CNN
        cnn_acc = test_cnn(X_train_cnn, X_test_cnn, y_train, y_test)
        
        # Test 8: Evaluation
        test_evaluation()
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("✅ ALL TESTS COMPLETED SUCCESSFULLY!")
        logger.info("="*60)
        logger.info(f"\nAccuracy Summary:")
        logger.info(f"  Random Forest: {rf_acc:.4f}")
        logger.info(f"  SVM: {svm_acc:.4f}")
        logger.info(f"  KNN: {knn_acc:.4f}")
        logger.info(f"  CNN: {cnn_acc:.4f}")
        logger.info(f"\nNext steps:")
        logger.info(f"  1. Download real dataset from Kaggle")
        logger.info(f"  2. Run: python main.py train")
        logger.info(f"  3. Run: python main.py streamlit")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ TEST FAILED: {e}", exc_info=True)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
