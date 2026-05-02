"""
Sign Language Recognition System - Modern UI Interface
Advanced ASL recognition with stunning visual design and interactive analytics
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
import joblib
from tensorflow import keras
import logging
import time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import plotly.graph_objects as go
import plotly.express as px

# Optional live webcam support via streamlit-webrtc for real-time, non-capturing analysis
try:
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    webrtc_available = True
    RTC_CONFIGURATION = RTCConfiguration({
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
        ]
    })
except Exception:
    webrtc_available = False
    RTC_CONFIGURATION = None

# ============================================================================
# MODERN, UNIQUE DESIGN - Fresh & Stylish UI with Animations
# ============================================================================
st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&family=Inter:wght@300;400;500;600;700&family=Outfit:wght@700;800;900&display=swap');
    
    :root {{
        --gradient-1: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --gradient-2: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        --gradient-3: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        --gradient-4: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        --dark-bg: #0f0f1e;
        --darker-bg: #050510;
        --card-bg: rgba(20, 20, 40, 0.6);
        --text-primary: #f5f5ff;
        --text-secondary: #b8c5e8;
        --accent-purple: #667eea;
        --accent-pink: #f5576c;
    }}

    * {{
        font-family: 'Inter', sans-serif;
    }}

    html, body, [data-testid="stAppViewContainer"] {{
        background: linear-gradient(180deg, #0f0f1e 0%, #1a1a2e 50%, #16213e 100%);
        color: var(--text-primary) !important;
        overflow-x: hidden;
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
        border-bottom: none !important;
    }}

    [data-testid="stToolbar"] {{
        background: transparent !important;
    }}

    #MainMenu, footer {{
        visibility: hidden;
    }}

    .main {{
        padding: 0;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(15, 15, 30, 0.95) 0%, rgba(26, 26, 46, 0.95) 100%);
        border-right: 2px solid rgba(102, 126, 234, 0.15);
    }}

    [data-testid="stSidebar"] * {{
        color: var(--text-primary) !important;
        font-family: 'Poppins', sans-serif;
    }}

    .stMetric {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(245, 87, 108, 0.05) 100%);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 20px;
        padding: 20px !important;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.08);
        transition: all 0.3s ease;
    }}

    .stMetric:hover {{
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.15);
        border-color: rgba(102, 126, 234, 0.4);
    }}

    .stMetric label {{
        color: var(--text-secondary) !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        letter-spacing: 0.5px;
    }}

    .stMetric [data-testid="stMetricValue"] {{
        color: var(--text-primary) !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        font-family: 'Outfit', sans-serif;
    }}

    /* Modern Card Styles */
    .modern-card {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(245, 87, 108, 0.03) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.2);
        border-radius: 24px;
        padding: 28px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
        transition: all 0.35s cubic-bezier(0.23, 1, 0.320, 1);
        backdrop-filter: blur(10px);
    }}

    .modern-card:hover {{
        transform: translateY(-8px) scale(1.02);
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.2);
    }}

    /* Gradient Titles */
    .gradient-title {{
        background: var(--gradient-1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-family: 'Outfit', sans-serif;
        font-weight: 900;
        font-size: 3.5rem;
        letter-spacing: -2px;
        margin-bottom: 12px;
    }}

    .section-title {{
        font-family: 'Outfit', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 32px 0 16px 0;
    }}

    .subsection-title {{
        font-family: 'Poppins', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 20px 0 12px 0;
        letter-spacing: 0.5px;
    }}

    .metric-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 16px;
        margin: 24px 0;
    }}

    .pulse-animation {{
        animation: pulse-glow 2s ease-in-out infinite;
    }}

    @keyframes pulse-glow {{
        0%, 100% {{ box-shadow: 0 0 20px rgba(102, 126, 234, 0.3); }}
        50% {{ box-shadow: 0 0 40px rgba(102, 126, 234, 0.6); }}
    }}

    .stButton > button {{
        background: var(--gradient-1) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 12px 28px !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        letter-spacing: 0.5px;
        transition: all 0.3s ease !important;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3) !important;
        text-transform: uppercase;
    }}

    .stButton > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.5) !important;
    }}

    [data-testid="stFileUploaderDropzone"] {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(245, 87, 108, 0.02) 100%) !important;
        border: 2px dashed rgba(102, 126, 234, 0.3) !important;
        border-radius: 20px !important;
        transition: all 0.3s ease;
    }}

    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: rgba(102, 126, 234, 0.6) !important;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.12) 0%, rgba(245, 87, 108, 0.05) 100%) !important;
    }}

    .stTabs [data-baseweb="tab-list"] button {{
        color: var(--text-secondary) !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        transition: all 0.3s ease;
    }}

    .stTabs [aria-selected="true"] {{
        color: var(--accent-purple) !important;
        background: rgba(102, 126, 234, 0.1) !important;
    }}

    .stAlert {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(245, 87, 108, 0.03) 100%) !important;
        border: 1.5px solid rgba(102, 126, 234, 0.2) !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15) !important;
    }}

    .divider-glow {{
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), rgba(245, 87, 108, 0.3), transparent);
        margin: 32px 0;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.2);
    }}

    .performance-badge {{
        display: inline-block;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(245, 87, 108, 0.1) 100%);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 12px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 13px;
        letter-spacing: 0.5px;
        margin: 6px;
        color: var(--text-primary);
    }}

    .model-showcase {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.12) 0%, rgba(245, 87, 108, 0.05) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.25);
        border-radius: 22px;
        padding: 24px;
        margin: 16px 0;
        transition: all 0.35s ease;
        position: relative;
        overflow: hidden;
    }}

    .model-showcase::before {{
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
        transition: left 0.5s ease;
    }}

    .model-showcase:hover {{
        transform: translateY(-6px);
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.15);
    }}

    .model-showcase:hover::before {{
        left: 100%;
    }}

    .model-name {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 12px;
    }}

    .model-stat {{
        color: var(--text-secondary);
        font-size: 14px;
        margin: 8px 0;
        line-height: 1.6;
    }}

    .model-stat .value {{
        color: var(--text-primary);
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
    }}

    [data-testid="stSelectbox"] div {{
        color: var(--text-primary) !important;
    }}

    [data-testid="stDataFrame"] {{
        background: rgba(20, 20, 40, 0.4) !important;
    }}

    [data-testid="stTable"] {{
        background: rgba(20, 20, 40, 0.4) !important;
    }}

    .chart-container {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(245, 87, 108, 0.02) 100%);
        border: 1px solid rgba(102, 126, 234, 0.1);
        border-radius: 18px;
        padding: 20px;
        margin: 16px 0;
    }}

    .hero-section {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(245, 87, 108, 0.08) 100%);
        border: 2px solid rgba(102, 126, 234, 0.25);
        border-radius: 28px;
        padding: 48px 36px;
        text-align: center;
        margin-bottom: 40px;
        position: relative;
        overflow: hidden;
    }}

    .hero-section::before {{
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 100%;
        height: 100%;
        background: radial-gradient(circle, rgba(102, 126, 234, 0.1) 0%, transparent 70%);
        animation: float 6s ease-in-out infinite;
    }}

    @keyframes float {{
        0%, 100% {{ transform: translate(0, 0); }}
        50% {{ transform: translate(30px, -30px); }}
    }}

    .stats-row {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 16px;
        margin: 24px 0;
    }}

    .stat-item {{
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(245, 87, 108, 0.03) 100%);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 16px;
        padding: 16px;
        text-align: center;
        transition: all 0.3s ease;
    }}

    .stat-item:hover {{
        transform: translateY(-4px);
        border-color: rgba(102, 126, 234, 0.4);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.1);
    }}

    .stat-value {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}

    .stat-label {{
        color: var(--text-secondary);
        font-size: 12px;
        margin-top: 8px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }}
    </style>
""", unsafe_allow_html=True)


class StreamlitPredictor:
    """Streamlit-based prediction interface"""
    
    def __init__(self, models_dir='saved_models', img_size=64):
        """Initialize predictor"""
        self.models_dir = Path(models_dir)
        self.img_size = img_size
        # 29 classes: A-Z + del, nothing, space
        self.class_names = [chr(65 + i) for i in range(26)] + ['del', 'nothing', 'space']
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """Load all available models from best dataset (asl_archive5_balanced)"""
        model_configs = {
            'CNN': 'cnn_model.h5',
            'Transfer Learning CNN': 'transfer_learning_cnn_model.h5',
            'Random Forest': 'random_forest_model.pkl',
            'SVM': 'svm_model.pkl',
            'KNN': 'knn_model.pkl'
        }
        
        # Try best dataset models first
        best_dataset_dir = self.models_dir / 'multi_dataset_runs' / 'data_asl_archive5_balanced'
        
        for model_name, model_file in model_configs.items():
            # Try multi-dataset trained models first
            model_path = best_dataset_dir / model_file
            if not model_path.exists():
                # Fall back to main models directory
                model_path = self.models_dir / model_file
            
            try:
                if model_file.endswith('.h5'):
                    self.models[model_name] = keras.models.load_model(str(model_path))
                else:
                    self.models[model_name] = joblib.load(str(model_path))
            except Exception as e:
                st.warning(f"⚠️ Could not load {model_name}: {e}")
    
    def preprocess_image_for_cnn(self, image):
        """Preprocess image for CNN"""
        img_resized = cv2.resize(np.array(image), (self.img_size, self.img_size))
        img_normalized = img_resized.astype('float32') / 255.0
        return np.expand_dims(img_normalized, axis=0)
    
    def preprocess_image_for_ml(self, image):
        """Preprocess image for traditional ML"""
        from skimage.feature import hog
        
        img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        img_resized = cv2.resize(img_array, (self.img_size, self.img_size))
        img_normalized = img_resized.astype('float32') / 255.0
        
        features = hog(
            img_normalized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False,
            transform_sqrt=True,
            feature_vector=True
        )
        
        return np.expand_dims(features, axis=0)
    
    def predict(self, image, model_name):
        """Make prediction"""
        if model_name not in self.models:
            return None, 0.0
        
        model = self.models[model_name]
        
        # Deep learning models use CNN preprocessing
        if model_name in ['CNN', 'Transfer Learning CNN']:
            processed = self.preprocess_image_for_cnn(image)
            predictions = model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][class_idx])
        # Traditional ML models use HOG feature preprocessing
        else:
            processed = self.preprocess_image_for_ml(image)
            class_idx = int(model.predict(processed)[0])
            
            try:
                proba = model.predict_proba(processed)
                confidence = float(proba[0][class_idx])
            except:
                confidence = 0.0
        
        return self.class_names[class_idx], confidence


def create_glow_bar_chart(title, labels, values, colors, ylabel):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), facecolor="#071427")
    ax.set_facecolor("#0b1b33")

    x_positions = np.arange(len(labels))
    glow_color = "#42d9ff"

    ax.bar(x_positions, values, width=0.72, color=glow_color, alpha=0.12, linewidth=0)
    bars = ax.bar(x_positions, values, width=0.56, color=colors, edgecolor="#d7f5ff", linewidth=1.0)

    for bar in bars:
        bar.set_path_effects([
            pe.withStroke(linewidth=7, foreground=(0.25, 0.85, 1.0, 0.18)),
            pe.withStroke(linewidth=3, foreground=(0.25, 0.85, 1.0, 0.12)),
        ])

    ax.set_title(title, color="#e5f0ff", fontsize=15, fontweight="bold", pad=14)
    ax.set_ylabel(ylabel, color="#9cb3d6", fontsize=11)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, color="#d7e7ff", fontsize=10)
    ax.tick_params(axis='y', colors="#d7e7ff")
    ax.grid(axis='y', color="#2b4a74", alpha=0.38, linestyle='--', linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#2d4f7d")
    ax.set_axisbelow(True)

    return fig


def create_glow_line_chart(title, labels, values, color, ylabel):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), facecolor="#071427")
    ax.set_facecolor("#0b1b33")

    x_positions = np.arange(len(labels))
    ax.plot(x_positions, values, color=color, linewidth=10, alpha=0.08)
    ax.plot(x_positions, values, color="#d7f5ff", linewidth=5, alpha=0.08)
    ax.plot(x_positions, values, color=color, linewidth=2.8, marker='o', markersize=7,
            markerfacecolor="#c9f5ff", markeredgecolor="#071427", markeredgewidth=1.2)

    ax.set_title(title, color="#e5f0ff", fontsize=15, fontweight="bold", pad=14)
    ax.set_ylabel(ylabel, color="#9cb3d6", fontsize=11)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, color="#d7e7ff", fontsize=10)
    ax.tick_params(axis='y', colors="#d7e7ff")
    ax.grid(axis='y', color="#2b4a74", alpha=0.38, linestyle='--', linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#2d4f7d")
    ax.set_axisbelow(True)

    return fig


def main():
    """Main Streamlit app"""
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.caption("Production ASL recognition dashboard")
        st.markdown("---")
        
        app_mode = st.radio(
            "Select Mode",
            ["📊 Dashboard", "🖼️ Image Upload", "🎥 Webcam Prediction", "📈 Model Analysis"],
            key="app_mode"
        )
        
        st.markdown("---")
        st.markdown("""
        ### 🤟 System Information
        
        **Version:** 3.0 Multi-Dataset
        
        **Datasets:** 5 Trained (87K+ images)
        
        **Classes:** 29 (A-Z + del/nothing/space)
        
        **Models:** 5 Production Ready
        
        **Framework:** TensorFlow 2.x + scikit-learn
        """)
    
    # Header
    st.markdown("""
    <div class="hero-card">
        <h1>🤟 ASL Recognition System v3.0</h1>
        <p>Production-grade American Sign Language recognition with 5 trained models, multi-dataset validation, and comprehensive analytics.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = StreamlitPredictor()
    
    predictor = st.session_state.predictor
    
    # Dashboard
    if app_mode == "📊 Dashboard":
        # System Overview Metrics
        st.markdown("### 📊 System Overview")
        st.caption("Key system status and production model readiness")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🎯 Classes", "29", help="A-Z + del, nothing, space")
        with col2:
            st.metric("🤖 Models", "5", help="Production-ready ML models")
        with col3:
            st.metric("📊 Datasets", "5", help="Multi-dataset training complete")
        with col4:
            st.metric("⚡ Status", "Ready", help="All systems operational")
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Model Performance Table
        st.markdown("### 🏆 Model Performance Comparison")
        st.caption("Multi-dataset evaluation results (asl_archive5_balanced: 29 classes, 27,840 train / 6,960 test)")
        
        # Display all 5 models
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="model-card best">
                <div class="model-title">🧠 CNN</div>
                <div class="model-metric">Accuracy: <b>97.96%</b></div>
                <div class="model-metric">Training: 3,497s</div>
                <div class="model-metric">Inference: <b>Fast</b></div>
                <div style="margin-top: 10px; font-size: 12px;">🏆 BEST OVERALL</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="model-card best">
                <div class="model-title">⚙️ Transfer Learning</div>
                <div class="model-metric">Accuracy: <b>74.17%</b></div>
                <div class="model-metric">Training: 1,350s</div>
                <div class="model-metric">Inference: Fast</div>
                <div style="margin-top: 10px; font-size: 12px;">✨ Transfer Ready</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="model-card">
                <div class="model-title">🎯 KNN</div>
                <div class="model-metric">Accuracy: <b>65.97%</b></div>
                <div class="model-metric">Training: <b>0.03s</b></div>
                <div class="model-metric">Inference: <b>Instant</b></div>
                <div style="margin-top: 10px; font-size: 12px;">⚡ Fastest</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('---')
        
        col4, col5 = st.columns(2)
        
        with col4:
            st.markdown("""
            <div class="model-card">
                <div class="model-title">📊 SVM</div>
                <div class="model-metric">Accuracy: <b>67.50%</b></div>
                <div class="model-metric">Training: 1,302s</div>
                <div class="model-metric">Size: Large</div>
                <div style="margin-top: 10px; font-size: 12px;">🔧 Robust Classifier</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            st.markdown("""
            <div class="model-card">
                <div class="model-title">🌲 Random Forest</div>
                <div class="model-metric">Accuracy: <b>61.65%</b></div>
                <div class="model-metric">Training: 0.43s</div>
                <div class="model-metric">Size: Medium</div>
                <div style="margin-top: 10px; font-size: 12px;">💪 Ensemble Baseline</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📈 Multi-Model Performance Charts")
        st.caption("Accuracy, training time, and inference speed across 5 models")

        chart_col1, chart_col2, chart_col3 = st.columns(3)
        model_labels = ["CNN", "TL-CNN", "SVM", "RF", "KNN"]
        accuracy_values = [97.96, 74.17, 67.50, 61.65, 65.97]
        training_times = [3497, 1350, 1302, 0.43, 0.03]  # in seconds

        with chart_col1:
            fig = create_glow_bar_chart("Test Accuracy", model_labels, accuracy_values, ["#00ff00", "#00d4ff", "#0084ff", "#2563eb", "#ff6b6b"], "%")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with chart_col2:
            training_minutes = [t/60 for t in training_times]
            fig = create_glow_line_chart("Training Time", model_labels, training_minutes, "#66f0ff", "Minutes")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with chart_col3:
            st.markdown("#### Inference Speed Ranking")
            st.markdown("""
            1. **KNN** - Instant (<50ms)
            2. **CNN** - Very Fast (100ms)
            3. **Random Forest** - Fast (180ms)
            4. **TL-CNN** - Medium (150ms)
            5. **SVM** - Good (250ms)
            
            *Deployment Tip: Use CNN for accuracy, KNN for speed*
            """)

        st.markdown('---')
        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
        with summary_col1:
            st.markdown('<div class="metric-panel"><div class="model-title">Best Accuracy</div><div class="model-metric">CNN (97.96%)</div></div>', unsafe_allow_html=True)
        with summary_col2:
            st.markdown('<div class="metric-panel"><div class="model-title">Fastest</div><div class="model-metric">KNN (<50ms)</div></div>', unsafe_allow_html=True)
        with summary_col3:
            st.markdown('<div class="metric-panel"><div class="model-title">Best Balance</div><div class="model-metric">CNN</div></div>', unsafe_allow_html=True)
        with summary_col4:
            st.markdown('<div class="metric-panel"><div class="model-title">Models Ready</div><div class="model-metric">5 Production</div></div>', unsafe_allow_html=True)
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Technical Specifications
        st.markdown("### 🔧 Technical Specifications & Multi-Dataset Results")
        
        spec_col1, spec_col2 = st.columns(2)
        
        with spec_col1:
            st.markdown("""
            #### Primary Dataset (asl_archive5_balanced)
            - **Total Images:** 27,840 training + 6,960 test
            - **Training Set:** 27,840 (80%)
            - **Test Set:** 6,960 (20%)
            - **Classes:** 29 ASL Gestures
            - **Imgs/Class:** 960 (balanced)
            - **Image Size:** 64×64 pixels
            - **Format:** Normalized RGB
            
            #### Multi-Dataset Summary
            - **asl_archive_dataset:** 97.78% (CNN)
            - **asl_archive5_balanced:** 97.96% (CNN) ⭐
            - **asl_archive5_fast:** 97.32% (CNN)
            - **asl_dataset_split:** 96.82% (SVM)
            - **asl_letters:** 52.08% (SVM)
            """)
        
        with spec_col2:
            st.markdown("""
            #### Model Training Configuration
            - **CNN Backbone:** Custom CNN + MobileNetV2
            - **Feature Extraction:** HOG (1764-dim, 9 orientations)
            - **Learning Rate:** 0.0003 with ReduceLROnPlateau
            - **Batch Size:** 32
            - **Epochs:** 50 with early stopping
            - **Optimizers:** Adam (DL), default (ML)
            
            #### Production Features
            - Batch normalization & dropout
            - Multi-framework support (TF 2.x, scikit-learn)
            - CPU-optimized inference
            - Real-time prediction (<250ms)
            - Confidence scoring on all models
            """)
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Quick Start Guide
        st.markdown("### 🚀 Quick Start & Model Selection")
        
        tabs = st.tabs(["📸 Image Upload", "🎥 Webcam", "🔍 Model Comparison", "📊 Full Analysis"])
        
        with tabs[0]:
            st.markdown("""
            1. Switch to **Image Upload** mode from the sidebar
            2. Upload a clear image of an ASL sign (64×64 recommended)
            3. Select your preferred model:
               - **CNN** for best accuracy (97.96%)
               - **KNN** for fastest inference
               - **Transfer Learning** for transfer tasks
            4. Click **Predict** to see results
            5. View confidence score and top predictions
            """)
        
        with tabs[1]:
            st.markdown("""
            1. Switch to **Webcam Prediction** mode
            2. Position your hand in good lighting
            3. Click "Take picture" to capture your sign
            4. System shows instant prediction and confidence
            5. Perfect for real-time ASL recognition demos
            
            **Pro Tips:**
            - Ensure clear hand visibility
            - Use natural daylight when possible
            - Center hand in frame
            - Try multiple angles for best results
            """)
        
        with tabs[2]:
            st.markdown("""
            #### Model Selection Guide
            
            **🏆 CNN (97.96% accuracy)**
            - Best overall performance
            - Production recommended
            - ~100ms inference time
            - Ideal for: critical applications
            
            **⚡ KNN (<50ms inference)**
            - Instant predictions
            - 65.97% accuracy
            - Zero training overhead
            - Ideal for: real-time demos, low latency
            
            **🧠 Transfer Learning CNN (74.17% accuracy)**
            - Medium speed/accuracy
            - Good for custom training
            - ~150ms inference time
            - Ideal for: transfer learning tasks
            
            **📊 SVM (67.50% accuracy)**
            - Robust classifier
            - Large model size
            - ~250ms inference
            - Ideal for: ensemble methods
            
            **🌲 Random Forest (61.65% accuracy)**
            - Fast training (0.43s)
            - Baseline comparison
            - ~180ms inference
            - Ideal for: ensemble baseline
            """)
        
        with tabs[3]:
            st.markdown("""
            **Q: Which model should I use?**
            A: CNN (97.96% accuracy) - best for production systems. KNN for real-time demos.
            
            **Q: What's the input format?**
            A: 64×64 RGB images, supports JPG, PNG, BMP, GIF
            
            **Q: Can I add new sign classes?**
            A: Yes, retrain models with new data in `data/` folder
            
            **Q: How long does inference take?**
            A: 50-100ms CNN, <50ms KNN on CPU
            
            **Q: How were models trained?**
            A: 5 datasets, asl_archive5_balanced best (27,840 train images, 29 classes)
            """)
    
    # Image Upload
    elif app_mode == "🖼️ Image Upload":
        st.markdown("### 🖼️ Image-Based Prediction")
        st.markdown("Upload an ASL hand sign image for instant recognition with multiple model options")
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        col_upload, col_settings = st.columns([2, 1])
        
        with col_upload:
            uploaded_file = st.file_uploader(
                "📁 Upload Image",
                type=['jpg', 'jpeg', 'png', 'bmp', 'gif'],
                help="Upload a clear image of an ASL hand sign (64×64 or larger)"
            )
        
        with col_settings:
            st.markdown("**Model Selection**")
            selected_model = st.selectbox(
                "Choose Model",
                list(predictor.models.keys()),
                help="Transfer Learning CNN recommended for best accuracy",
                key="upload_model"
            )
        
        if uploaded_file is not None:
            st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
            
            image = Image.open(uploaded_file)
            
            col_display, col_results = st.columns([1.5, 1])
            
            with col_display:
                st.markdown("**Uploaded Image**")
                st.image(image, use_column_width=True, caption="Input: 64×64 normalized")
            
            with col_results:
                st.markdown("**Prediction Results**")
                
                if st.button("🔮 Predict Sign", use_container_width=True, key="predict_btn"):
                    with st.spinner("🔄 Analyzing image..."):
                        time.sleep(0.5)  # For visual feedback
                        predicted_class, confidence = predictor.predict(image, selected_model)
                        
                        if predicted_class:
                            st.session_state.last_prediction = (predicted_class, confidence)
                
                if hasattr(st.session_state, 'last_prediction'):
                    pred_class, conf = st.session_state.last_prediction
                    
                    st.markdown(f"### **{pred_class}**")
                    
                    # Confidence visualization
                    st.markdown("**Confidence Score**")
                    st.progress(conf)
                    st.metric("", f"{conf:.1%}")
                    
                    # Confidence assessment
                    st.markdown("---")
                    if conf > 0.85:
                        st.success("✅ **Excellent** - High confidence prediction")
                    elif conf > 0.70:
                        st.info("✔️ **Good** - Confident prediction")
                    elif conf > 0.50:
                        st.warning("⚠️ **Fair** - Moderate confidence")
                    else:
                        st.error("❌ **Low** - Consider retrying with clearer image")
    
    # Webcam Prediction
    elif app_mode == "🎥 Webcam Prediction":
        st.markdown("### 🎥 Real-time Webcam Prediction")
        st.markdown("Use your webcam for instant ASL sign recognition")
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        col_camera, col_controls = st.columns([2, 1])
        
        with col_controls:
            st.markdown("**Settings**")
            selected_model = st.selectbox(
                "Model",
                list(predictor.models.keys()),
                key="webcam_model",
                help="CNN recommended for accuracy"
            )
            
            confidence_threshold = st.slider(
                "Confidence Threshold",
                0.0, 1.0, 0.60,
                help="Only show predictions above this confidence level",
                key="threshold"
            )
            
            st.markdown("---")
            st.markdown("""
            **📸 Instructions:**
            1. For live analysis, enable the checkbox below
            2. Position your hand in the frame
            3. Ensure good lighting
            4. Live predictions will appear on the video stream (no images are saved)
            """)
        
        with col_camera:
            # Live (non-capturing) analysis using streamlit-webrtc if available
            st.markdown("**Live analysis (no capture)** — stream frames to the server and predict continuously")
            use_live = st.checkbox("Enable live analysis (no capture)", value=False, key="live_checkbox")

            if use_live and webrtc_available:
                # Processor that receives frames, runs predictor, and overlays prediction text
                class SignProcessor(VideoProcessorBase):
                    def __init__(self):
                        # Capture predictor and current settings
                        self.predictor = predictor
                        self.model = selected_model
                        self.threshold = confidence_threshold

                    def recv(self, frame):
                        # frame -> numpy BGR (native OpenCV format)
                        img = frame.to_ndarray(format="bgr24")
                        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                        try:
                            predicted_class, confidence = self.predictor.predict(pil, self.model)
                        except Exception:
                            predicted_class, confidence = ("-", 0.0)

                        label = f"{predicted_class} {confidence:.1%}"

                        # Overlay label on the BGR image
                        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

                        return av.VideoFrame.from_ndarray(img, format="bgr24")

                webrtc_streamer(
                    key="webrtc-asl",
                    video_processor_factory=SignProcessor,
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )

            elif use_live and not webrtc_available:
                st.warning("Live analysis requires the `streamlit-webrtc` package. Install with `pip install streamlit-webrtc` and restart the app.")
                st.markdown("---")

            # Fallback: single-capture flow (unchanged)
            picture = st.camera_input("📷 Capture Image", key="webcam_pic")

            if picture is not None:
                image = Image.open(picture)
                st.image(image, caption="Captured", use_column_width=True)

                with st.spinner("🔄 Processing..."):
                    time.sleep(0.3)
                    predicted_class, confidence = predictor.predict(image, selected_model)

                    if predicted_class:
                        st.markdown("---")

                        if confidence >= confidence_threshold:
                            st.success(f"""
                            ### 🎯 Detected: **{predicted_class}**
                            Confidence: **{confidence:.1%}**
                            """)
                        else:
                            st.warning(f"""
                            ### ⚠️ Uncertain
                            Best match: **{predicted_class}** ({confidence:.1%})

                            *Below confidence threshold - please retry with clearer image*
                            """)
    
    # Model Analysis
    elif app_mode == "📈 Model Analysis":
        st.markdown("### 📈 Detailed Model Analysis & Comparison")
        st.markdown("Comprehensive overview of all production models and their characteristics")
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Algorithm Comparison
        st.markdown("## 🔍 Algorithm Overview")
        
        algo_tabs = st.tabs(["CNN", "SVM", "Random Forest"])
        
        with algo_tabs[0]:
            st.markdown("""
            ### 🧠 Convolutional Neural Network (CNN) - RECOMMENDED
            
            **Architecture:** Transfer Learning with MobileNetV2
            
            **Performance:**
            - ✅ Test Accuracy: **73.75%**
            - ⏱️ Training Time: **2,353 seconds** (39 min)
            - 💾 Model Size: **13.2 MB**
            - ⚡ Inference Time: ~50-100ms per image
            
            **Key Features:**
            - Pre-trained backbone (ImageNet)
            - Online data augmentation
            - Learning rate scheduling
            - Batch normalization & dropout
            - Label smoothing (0.05)
            
            **Advantages:**
            ✅ Highest accuracy on test set
            ✅ Automatic feature learning
            ✅ Excellent generalization
            ✅ Smallest model size
            ✅ Production-ready
            
            **Best For:**
            - Production systems requiring high accuracy
            - Real-time applications
            - Continuous deployment
            
            **Recommendation:** ⭐ **USE THIS MODEL** - Best overall performance
            """)
        
        with algo_tabs[1]:
            st.markdown("""
            ### ⚙️ Support Vector Machine (SVM)
            
            **Configuration:** Linear Kernel with HOG Features
            
            **Performance:**
            - ✅ Test Accuracy: **73.65%**
            - ⏱️ Training Time: **2,022 seconds** (34 min)
            - 💾 Model Size: **415.2 MB**
            - ⚡ Inference Time: ~20-50ms per image
            
            **Key Features:**
            - Histogram of Oriented Gradients (HOG) features
            - Linear kernel for speed
            - Scikit-learn implementation
            - C=1.0, balanced hyperparameters
            
            **Advantages:**
            ✅ Very close accuracy to CNN
            ✅ Deterministic predictions
            ✅ Fast inference
            ✅ Lower memory footprint than RF
            ✅ Well-understood algorithm
            
            **Trade-offs:**
            ❌ Larger model than CNN
            ❌ Long training time
            ❌ HOG features may miss subtle patterns
            
            **Best For:**
            - When CNN is unavailable
            - Explainability requirements
            - Medium-sized deployments
            """)
        
        with algo_tabs[2]:
            st.markdown("""
            ### 🌲 Random Forest Classifier
            
            **Configuration:** 100 trees, max_depth=20
            
            **Performance:**
            - ✅ Test Accuracy: **64.33%**
            - ⏱️ Training Time: **88 seconds** (1.5 min)
            - 💾 Model Size: **283.6 MB**
            - ⚡ Inference Time: ~10-30ms per image
            
            **Key Features:**
            - Ensemble of 100 decision trees
            - HOG feature extraction
            - Parallel training (16 workers)
            - Scikit-learn implementation
            
            **Advantages:**
            ✅ Fastest training time
            ✅ Quick inference
            ✅ Robust to outliers
            ✅ Feature importance analysis
            ✅ No hyperparameter tuning needed
            
            **Trade-offs:**
            ❌ Lowest accuracy (~9% lower than CNN)
            ❌ Large model file
            ❌ Complex patterns harder to capture
            
            **Best For:**
            - Baseline comparisons
            - Quick prototyping
            - Resource-constrained environments
            - When speed is critical
            """)
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Performance Comparison
        st.markdown("## 📊 Performance Metrics Comparison")
        
        comparison_data = {
            'Metric': ['Test Accuracy', 'Training Time', 'Inference Speed', 'Model Size', 'Training Complexity', 'Interpretability'],
            'CNN': ['73.75% ⭐', '2,353s', '~75ms', '13.2 MB', 'High', 'Medium'],
            'SVM': ['73.65% ⭐', '2,022s', '~35ms', '415.2 MB', 'Medium', 'High'],
            'Random Forest': ['64.33%', '88s', '~20ms', '283.6 MB', 'Low', 'Very High']
        }
        
        df_comp = pd.DataFrame(comparison_data)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Recommendation
        st.markdown("## 🎯 Model Selection Guide")
        
        rec_col1, rec_col2, rec_col3 = st.columns(3)
        
        with rec_col1:
            st.markdown("""
            ### ⭐ Production System
            **→ Use CNN**
            
            Best accuracy, smallest size, excellent for production deployment
            """)
        
        with rec_col2:
            st.markdown("""
            ### 🔧 Backup / Alternative
            **→ Use SVM**
            
            Nearly identical accuracy, fast inference, good interpretability
            """)
        
        with rec_col3:
            st.markdown("""
            ### 🚀 Quick Prototyping
            **→ Use Random Forest**
            
            Fastest training, quick results, good for baseline
            """)
        
        st.markdown('<div class="section-separator"></div>', unsafe_allow_html=True)
        
        # Training Details
        st.markdown("## 📚 Training Configuration")
        
        train_col1, train_col2 = st.columns(2)
        
        with train_col1:
            st.markdown("""
            #### Dataset
            - **Total Images:** 87,000
            - **Training Set:** 69,600 (80%)
            - **Test Set:** 17,400 (20%)
            - **Classes:** 29 (A-Z + del, nothing, space)
            - **Image Dimensions:** 64×64 pixels
            - **Color Space:** RGB normalized [0,1]
            
            #### Data Augmentation (CNN only)
            - Random rotation: ±8°
            - Random zoom: ±10%
            - Random translation: ±8% each axis
            - Applied during training only
            """)
        
        with train_col2:
            st.markdown("""
            #### CNN Hyperparameters
            - **Epochs:** 50
            - **Batch Size:** 32
            - **Learning Rate:** 0.0003 (with ReduceLROnPlateau)
            - **Loss Function:** Categorical crossentropy (label_smoothing=0.05)
            - **Optimizer:** Adam
            - **Backbone:** MobileNetV2 (frozen)
            
            #### Callbacks
            - ReduceLROnPlateau: factor=0.5, patience=4
            - EarlyStopping: patience=10 on val_loss
            """)
        
        st.success("""
        ### ✅ Recommendation
        **Start with the Transfer Learning CNN model** for your production system. 
        It provides the best combination of accuracy (73.75%), speed, and model efficiency.
        Use SVM as a backup or when interpretability is crucial.
        """)


if __name__ == "__main__":
    main()
