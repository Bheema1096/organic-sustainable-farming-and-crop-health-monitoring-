"""
GreenAI Configuration File
===========================
Project: GreenAI - AI-Powered Sustainable Organic Farming and Crop Health Monitoring
Faculty Coordinator: Dr. Qawsar Gulzar
Domain: AgriTech, AI & ML, Computer Vision, Sustainable Computing

This file defines all project configurations, paths, class labels, sensor boundaries,
and standalone demonstration presets.
"""

import os
from pathlib import Path

# ==============================================================================
# 1. Base Paths & Directories
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent

# Primary PlantVillage dataset directory (unzipped location)
DATASET_DIR = Path(r"C:\Users\bheemalinga\Downloads\PlantVillage-Dataset-master\PlantVillage-Dataset-master\raw\color")

# Fallback dataset directories in case of custom path setup
FALLBACK_DATASET_DIRS = [
    Path(r"C:\Users\bheemalinga\Downloads\PlantVillage-Dataset-master\PlantVillage-Dataset-master\raw\color"),
    Path(r"C:\Users\bheemalinga\Downloads\PlantVillage\raw\color"),
    Path(r"C:\Users\bheemalinga\Downloads\PlantVillage\color"),
    BASE_DIR / "data" / "color",
]

# Model checkpoints directory
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Reports and export directory
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Saved model paths
CUSTOM_CNN_WEIGHTS = CHECKPOINT_DIR / "custom_cnn_best.pth"
MOBILENET_V2_WEIGHTS = CHECKPOINT_DIR / "mobilenet_v2_best.pth"
EFFICIENTNET_B0_WEIGHTS = CHECKPOINT_DIR / "efficientnet_b0_best.pth"
QUANTIZED_MOBILENET_WEIGHTS = CHECKPOINT_DIR / "mobilenet_v2_int8.pth"
METRICS_JSON_PATH = REPORTS_DIR / "model_comparison_metrics.json"

# ==============================================================================
# 2. All 38 PlantVillage Classes (14 Crops)
# ==============================================================================
ALL_38_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

NUM_CLASSES = len(ALL_38_CLASSES)
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(ALL_38_CLASSES)}
IDX_TO_CLASS = {idx: cls_name for idx, cls_name in enumerate(ALL_38_CLASSES)}

# ==============================================================================
# 3. Model & Training Hyperparameters
# ==============================================================================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 is safe for Windows multi-processing
NUM_EPOCHS = 15
LEARNING_RATE_CNN = 1e-3
LEARNING_RATE_MOBILENET = 5e-4
LEARNING_RATE_EFFICIENTNET = 3e-4
WEIGHT_DECAY = 1e-4

# ImageNet normalization statistics
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Dataset split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

# ==============================================================================
# 4. Standalone Soil Sensor Boundaries & Units
# ==============================================================================
SENSOR_RANGES = {
    "moisture": {"min": 0.0, "max": 100.0, "optimal_min": 50.0, "optimal_max": 75.0, "unit": "%"},
    "water_sensor": {"min": 0.0, "max": 100.0, "optimal_min": 50.0, "optimal_max": 75.0, "unit": "%"},
    "nitrogen": {"min": 0.0, "max": 350.0, "optimal_min": 180.0, "optimal_max": 280.0, "unit": "mg/kg (ppm)"},
    "phosphorus": {"min": 0.0, "max": 120.0, "optimal_min": 30.0, "optimal_max": 65.0, "unit": "mg/kg (ppm)"},
    "potassium": {"min": 0.0, "max": 350.0, "optimal_min": 150.0, "optimal_max": 250.0, "unit": "mg/kg (ppm)"},
    "ph": {"min": 3.5, "max": 9.5, "optimal_min": 6.0, "optimal_max": 7.5, "unit": "pH"},
    "temperature": {"min": 10.0, "max": 48.0, "optimal_min": 20.0, "optimal_max": 30.0, "unit": "°C"},
    "humidity": {"min": 15.0, "max": 100.0, "optimal_min": 55.0, "optimal_max": 80.0, "unit": "%"},
    "rainfall": {"min": 0.0, "max": 300.0, "optimal_min": 50.0, "optimal_max": 150.0, "unit": "mm"},
}

# ==============================================================================
# 5. Standalone Software Demo Presets for Faculty Evaluation
# ==============================================================================
DEMO_PRESETS = {
    "Preset 1: Drought / Severe Water Stress": {
        "description": "Simulates dry arid conditions triggering immediate smart irrigation.",
        "moisture": 18.0,
        "water_sensor": 15.0,
        "nitrogen": 195.0,
        "phosphorus": 38.0,
        "potassium": 185.0,
        "ph": 6.8,
        "temperature": 34.5,
        "humidity": 30.0,
        "rainfall": 5.0,
        "crop": "Tomato",
        "area_hectares": 2.0,
    },
    "Preset 2: Nitrogen-Deficient Soil": {
        "description": "Simulates depleted organic nitrogen requiring vermicompost and Bio-NPK.",
        "moisture": 62.0,
        "water_sensor": 60.0,
        "nitrogen": 85.0,
        "phosphorus": 45.0,
        "potassium": 190.0,
        "ph": 6.6,
        "temperature": 26.0,
        "humidity": 65.0,
        "rainfall": 60.0,
        "crop": "Corn_(maize)",
        "area_hectares": 3.5,
    },
    "Preset 3: Acidic Soil Stress": {
        "description": "Simulates low pH soil requiring organic agricultural lime and biochar amendment.",
        "moisture": 58.0,
        "water_sensor": 55.0,
        "nitrogen": 210.0,
        "phosphorus": 22.0,
        "potassium": 140.0,
        "ph": 5.1,
        "temperature": 24.0,
        "humidity": 70.0,
        "rainfall": 80.0,
        "crop": "Potato",
        "area_hectares": 1.5,
    },
    "Preset 4: Optimal Balanced Organic Soil": {
        "description": "Simulates high-fertility organic farm with maximum sustainability score.",
        "moisture": 68.0,
        "water_sensor": 72.0,
        "nitrogen": 240.0,
        "phosphorus": 52.0,
        "potassium": 220.0,
        "ph": 6.7,
        "temperature": 25.0,
        "humidity": 68.0,
        "rainfall": 95.0,
        "crop": "Tomato",
        "area_hectares": 2.5,
    },
}

def resolve_dataset_path() -> Path:
    """Finds and returns the existing dataset directory."""
    for candidate in FALLBACK_DATASET_DIRS:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return DATASET_DIR
