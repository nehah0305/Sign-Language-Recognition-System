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
import time
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Optional live webcam support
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
# MODERN DESIGN - Fresh & Stylish UI with Smooth Animations
# ============================================================================
st.set_page_config(
    page_title="ASL Recognition Pro",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&family=Inter:wght@300;400;500;600;700&family=Outfit:wght@700;800;900&display=swap');
    
    :root {
        --gradient-purple: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --gradient-pink: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        --gradient-cyan: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        --dark-bg: #0f0f1e;
        --text-primary: #f5f5ff;
        --text-secondary: #b8c5e8;
    }

    * {
        font-family: 'Inter', sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #0f0f1e 0%, #1a1a2e 50%, #16213e 100%);
        color: var(--text-primary) !important;
        overflow-x: hidden;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
    }

    [data-testid="stToolbar"] {
        background: transparent !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 15, 30, 0.97) 0%, rgba(26, 26, 46, 0.97) 100%);
        border-right: 2px solid rgba(102, 126, 234, 0.2);
    }

    [data-testid="stSidebar"] * {
        color: var(--text-primary) !important;
        font-family: 'Poppins', sans-serif;
    }

    /* Gradient Titles */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 800 !important;
    }

    .gradient-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem;
        letter-spacing: -1px;
        margin-bottom: 16px;
    }

    .section-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.2rem;
        margin-top: 32px;
        margin-bottom: 16px;
    }

    /* Hero Section */
    .hero-section {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(245, 87, 108, 0.08) 100%);
        border: 2px solid rgba(102, 126, 234, 0.25);
        border-radius: 32px;
        padding: 56px 48px;
        text-align: center;
        margin: 0 0 48px 0;
        position: relative;
        overflow: hidden;
    }

    .hero-section::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 100%;
        height: 100%;
        background: radial-gradient(circle, rgba(102, 126, 234, 0.1) 0%, transparent 70%);
        animation: float 6s ease-in-out infinite;
    }

    @keyframes float {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(30px, -30px); }
    }

    /* Modern Cards */
    .modern-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(245, 87, 108, 0.03) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.2);
        border-radius: 24px;
        padding: 32px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
        transition: all 0.35s cubic-bezier(0.23, 1, 0.32, 1);
        backdrop-filter: blur(10px);
    }

    .modern-card:hover {
        transform: translateY(-8px) scale(1.02);
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.2);
    }

    /* Stat Items */
    .stat-item {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(245, 87, 108, 0.05) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.2);
        border-radius: 20px;
        padding: 24px;
        text-align: center;
        transition: all 0.3s ease;
    }

    .stat-item:hover {
        transform: translateY(-6px);
        border-color: rgba(102, 126, 234, 0.4);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.15);
    }

    .stat-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 8px;
    }

    .stat-label {
        color: var(--text-secondary);
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }

    .stat-desc {
        color: var(--text-secondary);
        font-size: 12px;
        margin-top: 8px;
        opacity: 0.8;
    }

    /* Model Cards */
    .model-showcase {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.12) 0%, rgba(245, 87, 108, 0.05) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.25);
        border-radius: 22px;
        padding: 28px;
        margin: 12px 0;
        transition: all 0.35s ease;
        position: relative;
        overflow: hidden;
    }

    .model-showcase::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
        transition: left 0.5s ease;
    }

    .model-showcase:hover {
        transform: translateY(-6px);
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.15);
    }

    .model-showcase:hover::before {
        left: 100%;
    }

    .model-name {
        font-family: 'Outfit', sans-serif;
        font-size: 1.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 16px;
    }

    .model-stat {
        color: var(--text-secondary);
        font-size: 14px;
        margin: 10px 0;
        line-height: 1.7;
    }

    .model-stat .value {
        color: var(--text-primary);
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
    }

    /* Divider */
    .divider-glow {
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), rgba(245, 87, 108, 0.3), transparent);
        margin: 40px 0;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.2);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 14px 32px !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        letter-spacing: 0.5px;
        transition: all 0.3s ease !important;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 32px rgba(102, 126, 234, 0.5) !important;
    }

    /* Metrics */
    .stMetric {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(245, 87, 108, 0.05) 100%);
        border: 1.5px solid rgba(102, 126, 234, 0.2);
        border-radius: 20px;
        padding: 24px !important;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.08);
        transition: all 0.3s ease;
    }

    .stMetric:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.15);
        border-color: rgba(102, 126, 234, 0.4);
    }

    .stMetric label {
        color: var(--text-secondary) !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        letter-spacing: 0.5px;
    }

    .stMetric [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-size: 2.4rem !important;
        font-weight: 900 !important;
        font-family: 'Outfit', sans-serif;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] button {
        color: var(--text-secondary) !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        transition: all 0.3s ease;
    }

    .stTabs [aria-selected="true"] {
        color: #667eea !important;
        background: rgba(102, 126, 234, 0.1) !important;
    }

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(245, 87, 108, 0.02) 100%) !important;
        border: 2px dashed rgba(102, 126, 234, 0.3) !important;
        border-radius: 20px !important;
        transition: all 0.3s ease;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(102, 126, 234, 0.6) !important;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.12) 0%, rgba(245, 87, 108, 0.05) 100%) !important;
    }

    /* Alerts */
    .stAlert {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(245, 87, 108, 0.03) 100%) !important;
        border: 1.5px solid rgba(102, 126, 234, 0.2) !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15) !important;
    }

    /* Charts */
    .chart-container {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(245, 87, 108, 0.02) 100%);
        border: 1px solid rgba(102, 126, 234, 0.1);
        border-radius: 20px;
        padding: 24px;
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)


class StreamlitPredictor:
    """Modern prediction interface"""
    
    def __init__(self, models_dir='saved_models', img_size=64):
        self.models_dir = Path(models_dir)
        self.img_size = img_size
        self.class_names = [chr(65 + i) for i in range(26)] + ['del', 'nothing', 'space']
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """Load all available models"""
        model_configs = {
            'CNN': 'cnn_model.h5',
            'Transfer Learning CNN': 'transfer_learning_cnn_model.h5',
            'Random Forest': 'random_forest_model.pkl',
            'SVM': 'svm_model.pkl',
            'KNN': 'knn_model.pkl'
        }
        
        best_dataset_dir = self.models_dir / 'multi_dataset_runs' / 'data_asl_archive5_balanced'
        
        for model_name, model_file in model_configs.items():
            model_path = best_dataset_dir / model_file
            if not model_path.exists():
                model_path = self.models_dir / model_file
            
            try:
                if model_file.endswith('.h5'):
                    self.models[model_name] = keras.models.load_model(str(model_path))
                else:
                    self.models[model_name] = joblib.load(str(model_path))
            except Exception as e:
                pass
    
    def preprocess_image_for_cnn(self, image):
        img_resized = cv2.resize(np.array(image), (self.img_size, self.img_size))
        img_normalized = img_resized.astype('float32') / 255.0
        return np.expand_dims(img_normalized, axis=0)
    
    def preprocess_image_for_ml(self, image):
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
        if model_name not in self.models:
            return None, 0.0
        
        model = self.models[model_name]
        
        if model_name in ['CNN', 'Transfer Learning CNN']:
            processed = self.preprocess_image_for_cnn(image)
            predictions = model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][class_idx])
        else:
            processed = self.preprocess_image_for_ml(image)
            class_idx = int(model.predict(processed)[0])
            try:
                proba = model.predict_proba(processed)
                confidence = float(proba[0][class_idx])
            except:
                confidence = 0.0
        
        return self.class_names[class_idx], confidence


def create_interactive_bar_chart(title, labels, values):
    """Create interactive Plotly bar chart"""
    colors = ['#667eea', '#764ba2', '#f5576c', '#f093fb', '#00f2fe']
    
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=values,
            marker=dict(
                color=colors[:len(labels)],
                line=dict(color='rgba(102,126,234,0.3)', width=2)
            ),
            text=[f'{v:.1f}%' for v in values],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>Accuracy: %{y:.2f}%<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=title,
        font=dict(family="Inter", size=14, color='#f5f5ff'),
        plot_bgcolor='rgba(102,126,234,0.05)',
        paper_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified',
        height=400,
        margin=dict(t=50, b=50, l=50, r=50)
    )
    
    return fig


def create_interactive_line_chart(title, labels, values):
    """Create interactive Plotly line chart"""
    fig = go.Figure(data=[
        go.Scatter(
            x=labels,
            y=values,
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10, color='#f5576c', line=dict(color='#667eea', width=2)),
            fill='tozeroy',
            fillcolor='rgba(102,126,234,0.1)',
            hovertemplate='<b>%{x}</b><br>Time: %{y:.2f}m<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=title,
        font=dict(family="Inter", size=14, color='#f5f5ff'),
        plot_bgcolor='rgba(102,126,234,0.05)',
        paper_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified',
        height=400,
        margin=dict(t=50, b=50, l=50, r=50)
    )
    
    return fig


def main():
    """Main application"""
    
    # Sidebar
    with st.sidebar:
        st.markdown('<p style="font-size:24px; font-weight:800; margin-bottom:8px;">🤟 ASL Pro</p>', unsafe_allow_html=True)
        st.markdown('<p style="color:#b8c5e8; font-size:13px; margin-bottom:20px;">Sign Language Recognition</p>', unsafe_allow_html=True)
        st.divider()
        
        selected_mode = st.radio(
            "Navigation",
            ["Dashboard", "Predict Image", "Webcam Live", "Analytics"],
            label_visibility="collapsed",
            key="nav_mode"
        )
        
        st.divider()
        st.markdown("### 📊 System Info")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Classes", "29")
        with col2:
            st.metric("Models", "5")
        
        col3, col4 = st.columns(2)
        with col3:
            st.metric("Datasets", "5")
        with col4:
            st.metric("Status", "🟢 Ready")
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = StreamlitPredictor()
    
    predictor = st.session_state.predictor
    
    # Hero Section
    st.markdown("""
        <div class="hero-section">
            <div>
                <p style="font-size:3.5rem; font-weight:900; margin:0; background:linear-gradient(135deg,#667eea 0%,#764ba2 50%,#f5576c 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
                    ASL Recognition Pro
                </p>
                <p style="color:#b8c5e8; font-size:16px; margin:12px 0 0 0;">Next-generation sign language detection with AI-powered analytics</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Dashboard
    if selected_mode == "Dashboard":
        st.markdown('<h2 class="section-title">📊 Performance Dashboard</h2>', unsafe_allow_html=True)
        st.markdown('Comprehensive model metrics and system analytics')
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        # Key Stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
                <div class="stat-item">
                    <div class="stat-value">97.96%</div>
                    <div class="stat-label">BEST ACCURACY</div>
                    <div class="stat-desc">CNN Model</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
                <div class="stat-item">
                    <div class="stat-value"><50ms</div>
                    <div class="stat-label">FASTEST INFERENCE</div>
                    <div class="stat-desc">KNN Model</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
                <div class="stat-item">
                    <div class="stat-value">27.8K</div>
                    <div class="stat-label">TRAINING IMAGES</div>
                    <div class="stat-desc">Primary Dataset</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
                <div class="stat-item">
                    <div class="stat-value">29</div>
                    <div class="stat-label">GESTURE CLASSES</div>
                    <div class="stat-desc">A-Z + Special</div>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        # Model Performance
        st.markdown('<h2 class="section-title">🏆 Model Comparison</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_labels = ["CNN", "TL-CNN", "SVM", "RF", "KNN"]
            accuracy_values = [97.96, 74.17, 67.50, 61.65, 65.97]
            fig = create_interactive_bar_chart("Test Accuracy (%)", model_labels, accuracy_values)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            training_times = [3497/60, 1350/60, 1302/60, 0.43/60, 0.03/60]
            fig = create_interactive_line_chart("Training Time (Minutes)", model_labels, training_times)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        # Model Details
        st.markdown('<h2 class="section-title">📋 Detailed Model Analysis</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("""
                <div class="model-showcase">
                    <div class="model-name">🧠 CNN</div>
                    <div class="model-stat"><span class="value">97.96%</span> Accuracy</div>
                    <div class="model-stat"><span class="value">100ms</span> Inference</div>
                    <div class="model-stat"><span class="value">13.2MB</span> Model Size</div>
                    <div style="margin-top:12px; padding-top:12px; border-top:1px solid rgba(102,126,234,0.2);">
                        <span style="background:linear-gradient(135deg,#667eea 0%,#f5576c 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;font-weight:700;">🏆 RECOMMENDED</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
                <div class="model-showcase">
                    <div class="model-name">⚡ KNN</div>
                    <div class="model-stat"><span class="value">65.97%</span> Accuracy</div>
                    <div class="model-stat"><span class="value"><50ms</span> Inference</div>
                    <div class="model-stat"><span class="value">Instant</span> Training</div>
                    <div style="margin-top:12px; padding-top:12px; border-top:1px solid rgba(102,126,234,0.2);">
                        <span style="background:linear-gradient(135deg,#764ba2 0%,#00f2fe 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;font-weight:700;">💨 FASTEST</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        col3, col4 = st.columns([1, 1])
        
        with col3:
            st.markdown("""
                <div class="model-showcase">
                    <div class="model-name">🔧 SVM</div>
                    <div class="model-stat"><span class="value">67.50%</span> Accuracy</div>
                    <div class="model-stat"><span class="value">250ms</span> Inference</div>
                    <div class="model-stat"><span class="value">415MB</span> Model Size</div>
                    <div style="margin-top:12px; padding-top:12px; border-top:1px solid rgba(102,126,234,0.2);">
                        <span style="color:#b8c5e8; font-size:12px;">Robust Classifier</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
                <div class="model-showcase">
                    <div class="model-name">🌲 Random Forest</div>
                    <div class="model-stat"><span class="value">61.65%</span> Accuracy</div>
                    <div class="model-stat"><span class="value">180ms</span> Inference</div>
                    <div class="model-stat"><span class="value">284MB</span> Model Size</div>
                    <div style="margin-top:12px; padding-top:12px; border-top:1px solid rgba(102,126,234,0.2);">
                        <span style="color:#b8c5e8; font-size:12px;">Ensemble Baseline</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
    
    # Image Prediction
    elif selected_mode == "Predict Image":
        st.markdown('<h2 class="section-title">🖼️ Image Recognition</h2>', unsafe_allow_html=True)
        st.markdown('Upload an ASL sign image for instant prediction')
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1.2])
        
        with col1:
            st.markdown("**Upload Image**")
            uploaded_file = st.file_uploader(
                "Choose an image",
                type=['jpg', 'jpeg', 'png', 'bmp', 'gif'],
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("**Select Model**")
            selected_model = st.selectbox(
                "Model",
                list(predictor.models.keys()),
                label_visibility="collapsed"
            )
        
        if uploaded_file is not None:
            st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
            
            image = Image.open(uploaded_file)
            
            img_col, res_col = st.columns([1.2, 1])
            
            with img_col:
                st.image(image, use_column_width=True, caption="Uploaded Sign")
            
            with res_col:
                if st.button("🔮 Predict", use_container_width=True, key="predict_btn"):
                    with st.spinner("Analyzing..."):
                        time.sleep(0.3)
                        predicted_class, confidence = predictor.predict(image, selected_model)
                        st.session_state.last_prediction = (predicted_class, confidence)
                
                if hasattr(st.session_state, 'last_prediction'):
                    pred_class, conf = st.session_state.last_prediction
                    
                    st.markdown(f"""
                        <div style="text-align:center; padding:20px; background:linear-gradient(135deg,rgba(102,126,234,0.1) 0%,rgba(245,87,108,0.05) 100%);border:1.5px solid rgba(102,126,234,0.2);border-radius:16px;">
                            <div style="font-size:3rem; font-weight:900; background:linear-gradient(135deg,#667eea 0%,#f5576c 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text; margin-bottom:12px;">{pred_class}</div>
                            <div style="font-size:14px; color:#b8c5e8; margin-bottom:12px;">Predicted Sign</div>
                            <div style="width:100%; height:8px; background:rgba(102,126,234,0.1); border-radius:4px; overflow:hidden;">
                                <div style="height:100%; width:{conf*100}%; background:linear-gradient(90deg,#667eea,#f5576c); transition:width 0.3s ease;"></div>
                            </div>
                            <div style="font-size:14px; color:#f5f5ff; margin-top:8px; font-weight:700;">{conf*100:.1f}% Confidence</div>
                        </div>
                    """, unsafe_allow_html=True)
    
    # Webcam Live
    elif selected_mode == "Webcam Live":
        st.markdown('<h2 class="section-title">🎥 Live Webcam</h2>', unsafe_allow_html=True)
        st.markdown('Real-time ASL sign detection')
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1.2])
        
        with col2:
            st.markdown("**Settings**")
            selected_model = st.selectbox(
                "Model",
                list(predictor.models.keys()),
                key="webcam_model",
                label_visibility="collapsed"
            )
            
            confidence_threshold = st.slider(
                "Threshold",
                0.0, 1.0, 0.60,
                label_visibility="collapsed"
            )
        
        with col1:
            picture = st.camera_input("📷 Capture Sign", key="webcam_pic")
            
            if picture is not None:
                image = Image.open(picture)
                
                with st.spinner("Processing..."):
                    time.sleep(0.2)
                    predicted_class, confidence = predictor.predict(image, selected_model)
                    
                    if predicted_class:
                        if confidence >= confidence_threshold:
                            st.success(f"""
                            ### ✅ Detected: **{predicted_class}**
                            Confidence: **{confidence*100:.1f}%**
                            """)
                        else:
                            st.warning(f"⚠️ Uncertain: {predicted_class} ({confidence*100:.1f}%)")
    
    # Analytics
    elif selected_mode == "Analytics":
        st.markdown('<h2 class="section-title">📈 Advanced Analytics</h2>', unsafe_allow_html=True)
        st.markdown('Detailed performance insights and statistics')
        st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
        
        tabs = st.tabs(["📊 Metrics", "🔬 Technical", "💡 Tips"])
        
        with tabs[0]:
            st.markdown("### Model Performance Metrics")
            
            metrics_data = {
                'Model': ['CNN', 'Transfer Learning CNN', 'SVM', 'Random Forest', 'KNN'],
                'Accuracy': [97.96, 74.17, 67.50, 61.65, 65.97],
                'Training Time (s)': [3497, 1350, 1302, 0.43, 0.03],
                'Inference (ms)': [100, 150, 250, 180, 50],
                'Model Size (MB)': [13.2, 13.2, 415, 284, 10]
            }
            
            df = pd.DataFrame(metrics_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
        
        with tabs[1]:
            st.markdown("### Technical Specifications")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                **Dataset Configuration**
                - Training Images: 27,840
                - Test Images: 6,960
                - Classes: 29
                - Balance: Perfectly Balanced
                - Resolution: 64×64 px
                """)
            
            with col2:
                st.markdown("""
                **Model Features**
                - CNN Backbone: Custom + MobileNetV2
                - Feature Extraction: HOG (1764-dim)
                - Augmentation: Online Real-time
                - Batch Size: 32
                - Learning Rate: 0.0003
                """)
        
        with tabs[2]:
            st.markdown("""
            ### 💡 Usage Tips
            
            1. **For Accuracy**: Use CNN model (97.96%)
            2. **For Speed**: Use KNN model (<50ms)
            3. **For Balance**: Use CNN (best accuracy-speed ratio)
            4. **Image Requirements**: Clear hand visibility, good lighting
            5. **Best Results**: Center hand in frame, neutral background
            """)


if __name__ == "__main__":
    main()
