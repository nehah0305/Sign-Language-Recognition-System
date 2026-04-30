"""
Quick Start Guide and Verification Script
Verifies all dependencies and tests basic functionality
"""

import sys
import subprocess
import importlib.util
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def check_python_version():
    """Check if Python version is compatible"""
    logger.info("🔍 Checking Python version...")
    version = sys.version_info
    
    if version.major >= 3 and version.minor >= 8:
        logger.info(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        logger.error(f"❌ Python {version.major}.{version.minor} - Required: 3.8+")
        return False


def check_package(package_name, import_name=None):
    """Check if package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        logger.info(f"✅ {package_name:<30} - Installed")
        return True
    except ImportError:
        logger.error(f"❌ {package_name:<30} - NOT installed")
        return False


def check_dependencies():
    """Check all required dependencies"""
    logger.info("\n📦 Checking Dependencies...")
    logger.info("-" * 50)
    
    dependencies = [
        ('NumPy', 'numpy'),
        ('TensorFlow', 'tensorflow'),
        ('scikit-learn', 'sklearn'),
        ('OpenCV', 'cv2'),
        ('Pillow', 'PIL'),
        ('scikit-image', 'skimage'),
        ('SciPy', 'scipy'),
        ('Matplotlib', 'matplotlib'),
        ('Streamlit', 'streamlit'),
        ('joblib', 'joblib'),
        ('Pandas', 'pandas'),
    ]
    
    all_installed = True
    for package, import_name in dependencies:
        if not check_package(package, import_name):
            all_installed = False
    
    logger.info("-" * 50)
    
    if all_installed:
        logger.info("✅ All dependencies installed!")
        return True
    else:
        logger.error("\n❌ Some dependencies are missing.")
        logger.info("Install them with:")
        logger.info("  pip install -r requirements.txt")
        return False


def check_directories():
    """Check if required directories exist"""
    logger.info("\n📁 Checking Directories...")
    logger.info("-" * 50)
    
    from pathlib import Path
    
    directories = [
        'data',
        'models',
        'saved_models',
        'outputs'
    ]
    
    all_exist = True
    for directory in directories:
        path = Path(directory)
        if path.exists():
            logger.info(f"✅ {directory:<30} - Exists")
        else:
            logger.info(f"⚠️  {directory:<30} - Will be created")
            path.mkdir(parents=True, exist_ok=True)
    
    logger.info("-" * 50)
    return True


def test_imports():
    """Test if main modules can be imported"""
    logger.info("\n🧪 Testing Module Imports...")
    logger.info("-" * 50)
    
    modules = [
        'dataset_loader',
        'preprocessing',
        'feature_extraction',
        'train',
        'evaluate',
        'realtime',
        'config'
    ]
    
    all_imported = True
    for module in modules:
        try:
            __import__(module)
            logger.info(f"✅ {module:<30} - Imported")
        except Exception as e:
            logger.error(f"❌ {module:<30} - Import failed: {e}")
            all_imported = False
    
    logger.info("-" * 50)
    return all_imported


def test_basic_functionality():
    """Test basic functionality"""
    logger.info("\n⚙️  Testing Basic Functionality...")
    logger.info("-" * 50)
    
    try:
        # Test dataset loader
        from dataset_loader import create_synthetic_dataset
        X, y, classes = create_synthetic_dataset(10, 26, 64)
        logger.info(f"✅ Synthetic dataset creation - OK")
        logger.info(f"   Generated {len(X)} samples, {len(classes)} classes")
        
        # Test preprocessing
        from preprocessing import Preprocessor
        preprocessor = Preprocessor()
        X_norm = preprocessor.normalize(X)
        logger.info(f"✅ Image normalization - OK")
        logger.info(f"   Range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
        
        # Test feature extraction
        from feature_extraction import FeatureExtractor
        extractor = FeatureExtractor()
        X_gray = preprocessor.grayscale(X)
        features = extractor.extract_hog_features(X_gray)
        logger.info(f"✅ HOG feature extraction - OK")
        logger.info(f"   Feature shape: {features.shape}")
        
        logger.info("-" * 50)
        return True
        
    except Exception as e:
        logger.error(f"❌ Functionality test failed: {e}", exc_info=True)
        return False


def show_setup_instructions():
    """Show detailed setup instructions"""
    logger.info("\n" + "="*60)
    logger.info("📋 COMPLETE SETUP INSTRUCTIONS")
    logger.info("="*60)
    
    logger.info("""
1. CREATE VIRTUAL ENVIRONMENT (Recommended)
   ✓ Windows:  python -m venv venv && venv\\Scripts\\activate
   ✓ Mac/Linux: python -m venv venv && source venv/bin/activate

2. INSTALL DEPENDENCIES
   ✓ pip install -r requirements.txt

3. DOWNLOAD DATASET (if using real data)
   ✓ Visit: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
   ✓ Download dataset (requires Kaggle account)
   ✓ Extract to: data/asl_alphabet/

4. TRAIN MODELS
   ✓ python main.py train
   ✓ Or: python train.py

5. RUN REAL-TIME PREDICTION
   ✓ python main.py realtime
   ✓ Or: python realtime.py

6. LAUNCH WEB INTERFACE
   ✓ python main.py streamlit
   ✓ Or: streamlit run app.py

7. VIEW RESULTS
   ✓ Check outputs/ for visualizations
   ✓ Check saved_models/ for trained models
    """)


def main():
    """Run all checks"""
    logger.info("="*60)
    logger.info("🤟 SIGN LANGUAGE RECOGNITION SYSTEM - SETUP VERIFICATION")
    logger.info("="*60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Directories", check_directories),
        ("Module Imports", test_imports),
        ("Basic Functionality", test_basic_functionality),
    ]
    
    results = {}
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            logger.error(f"Error in {check_name}: {e}")
            results[check_name] = False
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("📊 VERIFICATION SUMMARY")
    logger.info("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check_name, result in results.items():
        status = "✅" if result else "❌"
        logger.info(f"{status} {check_name}")
    
    logger.info(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        logger.info("\n✅ System is ready! You can now proceed with training.")
        show_setup_instructions()
        return 0
    else:
        logger.info("\n❌ Please fix the issues above and try again.")
        show_setup_instructions()
        return 1


if __name__ == "__main__":
    sys.exit(main())
