# 🚀 Complete Setup Guide

This guide walks you through setting up and running the Sign Language Recognition System on your machine.

---

## ✅ Prerequisites

- **Python 3.8 or higher**
- **Git** (for version control)
- **Webcam** (for real-time prediction)
- **~4GB disk space** (for dataset and models)
- **~2GB RAM** (minimum; 4GB+ recommended)

---

## 📋 Step-by-Step Installation

### Step 1: Clone the Repository

```bash
# Using Git
git clone https://github.com/yourusername/Sign-Language-Recognition-System.git
cd Sign-Language-Recognition-System

# Or download ZIP and extract
# Then navigate to the folder in terminal
```

### Step 2: Create Virtual Environment (Recommended)

**Why virtual environment?**
- Isolates project dependencies
- Prevents conflicts with other Python projects
- Easy to remove (just delete folder)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Verify activation:**
```bash
# You should see (venv) at the beginning of terminal line
# Python should be in venv
python --version
which python  # On Mac/Linux
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**What gets installed:**
- tensorflow - Deep learning framework
- scikit-learn - ML algorithms
- opencv-python - Computer vision
- numpy, pandas - Data processing
- matplotlib - Visualization
- streamlit - Web interface

**Installation time:** ~5-15 minutes depending on internet speed

### Step 5: Verify Installation

```bash
python setup_verify.py
```

**Expected output:**
```
✅ Python 3.8+ - OK
✅ All dependencies installed
✅ Directories created
✅ Modules import successfully
✅ Basic functionality works
```

---

## 📥 Dataset Setup

### Option A: Real Dataset (Recommended)

#### 1. Download ASL Alphabet Dataset

1. Go to: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
2. Click "Download" button
3. You'll need a free Kaggle account
4. Download size: ~370 MB

#### 2. Extract Dataset

**Windows:**
- Right-click ZIP file → Extract All
- Extract to: `Sign-Language-Recognition-System\data\asl_alphabet`

**Mac/Linux:**
```bash
unzip asl-alphabet.zip -d data/asl_alphabet
```

#### 3. Verify Structure

```
Sign-Language-Recognition-System/
└── data/
    └── asl_alphabet/
        ├── asl_alphabet_train/
        │   ├── A/ (800+ images)
        │   ├── B/ (800+ images)
        │   ├── C/ (800+ images)
        │   └── ... (A-Z folders)
        └── asl_alphabet_test/
            ├── A/
            ├── B/
            └── ... (A-Z folders)
```

### Option B: Synthetic Dataset (For Testing)

If you don't have the real dataset, the system can generate synthetic data:

1. Open `config.py`
2. Change: `'use_synthetic_data': True`
3. System will generate 1000 random images

**Note:** Synthetic data gives lower accuracy; use only for testing/development.

---

## 🎓 Training Models

### Quick Training (Synthetic Data)

```bash
# Configure for synthetic data in config.py
python main.py train
```

**Time:** ~2-3 minutes
**Output:** Models saved to `saved_models/`

### Full Training (Real Dataset)

```bash
# Make sure dataset is downloaded first
python main.py train
```

**Time:** ~15-30 minutes (depends on CPU)
**Note:** CNN takes longest; Random Forest is fastest

### Manual Training (Step-by-Step)

```python
from train import TrainingPipeline

pipeline = TrainingPipeline()
pipeline.load_data(use_synthetic=False)  # or True for testing
pipeline.preprocess_for_cnn()
pipeline.extract_features()
pipeline.train_cnn()
pipeline.train_random_forest()
pipeline.train_svm()
pipeline.train_knn()
```

---

## 🎥 Real-Time Prediction

### Using Command Line

```bash
python main.py realtime
```

**Usage:**
1. Select model (1-4)
2. Webcam opens
3. Show sign to camera
4. Model predicts in real-time
5. Press Q to quit
6. Press S to save screenshot

### Using Python Script

```bash
python realtime.py
```

---

## 🌐 Web Interface

### Launch Streamlit App

```bash
python main.py streamlit
```

**What happens:**
1. Streamlit starts on `http://localhost:8501`
2. Browser automatically opens
3. Interface includes:
   - Dashboard with system info
   - Image upload prediction
   - Webcam live prediction
   - Model analysis and comparison

### Closing Streamlit

- Press `Ctrl+C` in terminal
- Or close browser tab

---

## 📊 Generated Outputs

### After Training

Visualizations saved to `outputs/`:
```
outputs/
├── accuracy_comparison.png          # Model accuracy comparison
├── metrics_comparison.png           # Precision/Recall/F1 comparison
├── training_time_comparison.png     # Training time vs model
├── confusion_matrix_CNN.png         # CNN confusion matrix
├── confusion_matrix_Random Forest.png
├── confusion_matrix_SVM.png
├── confusion_matrix_KNN.png
├── training_history_CNN.png         # CNN training curves
└── per_class_metrics_CNN.png        # Per-letter metrics
```

### Trained Models

Models saved to `saved_models/`:
```
saved_models/
├── cnn_model.h5                     # CNN model (TensorFlow)
├── random_forest_model.pkl          # Random Forest
├── svm_model.pkl                    # SVM
└── knn_model.pkl                    # KNN
```

---

## 🔧 Configuration Options

Edit `config.py` to customize:

```python
# Image size
'img_size': 64,  # Change to 32, 128, etc.

# Training parameters
'epochs': 50,    # More epochs = more training time
'batch_size': 32,  # Smaller = less memory

# Model selection
'train_cnn': True,      # Train CNN?
'train_rf': True,       # Train Random Forest?
'train_svm': True,      # Train SVM?
'train_knn': True,      # Train KNN?

# Feature extraction
'feature_type': 'hog',  # 'hog', 'pixel', 'edge'
```

---

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"

**Solution:**
```bash
pip install --upgrade tensorflow
# Or if on macOS with Apple Silicon:
pip install tensorflow-macos
```

### Issue: "Webcam not working"

**Solutions:**
1. Check camera permissions in OS settings
2. Try different camera_id in config.py (0, 1, 2, etc.)
3. Close other apps using camera
4. Restart terminal/IDE

### Issue: "Out of memory during training"

**Solutions:**
```python
# In config.py, reduce:
'batch_size': 16,  # or 8
'img_size': 32,    # reduce image size
'epochs': 30,      # fewer epochs

# Or use mobile CNN
'model_type': 'mobile',
```

### Issue: "Cannot find dataset"

**Solutions:**
1. Verify dataset is in `data/asl_alphabet/`
2. Check folder structure (train/ and test/ folders?)
3. Or use synthetic data: `'use_synthetic_data': True`

### Issue: "Low accuracy (< 80%)"

**Solutions:**
1. Check dataset size (need ~20,000 images)
2. Train longer: increase `epochs` in config.py
3. Use data augmentation: `'apply_augmentation': True`
4. Try deeper CNN: `'model_type': 'deep'`

### Issue: "Slow inference/prediction"

**Solutions:**
1. Use smaller image: `'img_size': 32`
2. Use lighter model: `'model_type': 'mobile'`
3. Use Random Forest (fastest): ~10ms
4. Reduce preprocessing time

---

## 📚 Learning Path

### Beginner (Just want to use it):
1. ✅ Install dependencies
2. ✅ Download dataset
3. ✅ Run `python main.py train`
4. ✅ Run `python main.py streamlit`
5. ✅ Make predictions!

### Intermediate (Want to understand):
1. ✅ Read config.py comments
2. ✅ Review dataset_loader.py
3. ✅ Understand preprocessing.py
4. ✅ Study the 4 model implementations
5. ✅ Look at training pipeline

### Advanced (Want to modify):
1. ✅ Add custom preprocessing
2. ✅ Create new architectures
3. ✅ Add new algorithms
4. ✅ Ensemble models
5. ✅ Deploy to production

---

## 📈 Performance Expectations

### On ASL Dataset (26 classes, 3000 test images)

| Model | Accuracy | Training Time | Inference Time |
|-------|----------|----------------|-----------------|
| CNN | ~94% | 5-10 min | 50-100ms |
| Random Forest | ~88% | 1-2 min | 10-20ms |
| SVM | ~86% | 2-4 min | 20-30ms |
| KNN | ~84% | <1 sec | 100-500ms |

---

## 🚀 Next Steps

After successful setup:

1. **Explore Results:**
   - View confusion matrices
   - Compare model performance
   - Analyze per-class metrics

2. **Try Real-time:**
   - Test with your own signs
   - Adjust confidence threshold
   - Record performance

3. **Customize:**
   - Modify model architectures
   - Try different features
   - Adjust hyperparameters

4. **Optimize:**
   - Add preprocessing
   - Try data augmentation
   - Ensemble models

5. **Deploy:**
   - Convert to TensorFlow Lite
   - Create mobile app
   - Cloud deployment

---

## 💡 Tips & Best Practices

### Training Tips:
- Use real dataset for best results
- Start with synthetic data for testing
- Monitor training curves for overfitting
- Save checkpoints during training

### Prediction Tips:
- Ensure good lighting
- Keep hand in frame center
- Consistent background
- Test multiple angles

### Optimization Tips:
- Use validation set to detect overfitting
- Adjust batch size based on RAM
- Use GPU if available (faster training)
- Profile code to find bottlenecks

---

## 📞 Getting Help

### Documentation:
- README.md - Project overview
- Each module has docstrings
- Comments explain complex code
- config.py lists all parameters

### Debugging:
- Check logs: Look at console output
- Use logging module: `logger.info()`
- Run setup_verify.py to diagnose issues
- Check GitHub issues/discussions

### Resources:
- TensorFlow docs: https://tensorflow.org/
- scikit-learn: https://scikit-learn.org/
- OpenCV: https://opencv.org/
- Stack Overflow - Ask with `[tensorflow]` tag

---

## 🎉 Success Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] setup_verify.py passes all checks
- [ ] Dataset downloaded and extracted
- [ ] Training completed successfully
- [ ] Models saved in saved_models/
- [ ] Visualizations generated in outputs/
- [ ] Real-time prediction works
- [ ] Streamlit web app launches

**If all checked: You're ready to go! 🚀**

---

## 📝 Common Commands Reference

```bash
# Setup
python -m venv venv           # Create virtual environment
venv\Scripts\activate         # Activate (Windows)
source venv/bin/activate      # Activate (Mac/Linux)
pip install -r requirements.txt  # Install dependencies
python setup_verify.py        # Verify setup

# Training
python main.py train          # Train all models
python train.py               # Alternative training script
python config.py              # Show configuration

# Prediction
python main.py realtime       # Real-time prediction
python realtime.py            # Alternative
python main.py streamlit      # Web interface
streamlit run app.py          # Direct Streamlit

# Utilities
python main.py info           # Show system info
python setup_verify.py        # Verify installation
```

---

**Happy Sign Language Recognition! 🤟**
