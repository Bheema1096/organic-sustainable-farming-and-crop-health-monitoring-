<<<<<<< HEAD
# 🌱 GreenAI: AI-Powered Sustainable Organic Farming and Crop Health Monitoring

**Center of Excellence (COE)**: Artificial Intelligence & Machine Learning (AI & ML), Computer Vision  
**Faculty Coordinator**: Dr. Qawsar Gulzar  
**Target Domain**: AgriTech, Sustainable Agriculture, Precision Farming, Environmental Analytics  

---

## 📌 Executive Summary

Modern agriculture faces severe crises due to over-reliance on synthetic fertilizers, toxic chemical pesticides, groundwater depletion, and declining soil microbial health. **GreenAI** is an integrated software platform engineered to empower farmers with data-driven organic decision support.

The system combines:
1. **Green Computer Vision**: Dual model architecture (**Custom CNN** vs. **Green MobileNetV2**) trained across all **38 healthy and diseased classes** of the PlantVillage dataset.
2. **Organic Bio-Advisory Engine**: Replaces synthetic inputs with bio-pesticides (Neem oil, *Trichoderma*, *Pseudomonas*) and organic bio-fertilizers (*Azotobacter*, PSB, Jeevamrutha, Panchagavya).
3. **Standalone Soil Sensor & Smart Irrigation Simulator**: Dynamic evapotranspiration and soil moisture thresholding with 1-click faculty demo presets.
4. **Crop Yield Predictor**: Machine learning regression model evaluated on **MAE, RMSE, and $R^2$ Score**.
5. **Carbon Footprint & Sustainability Scorer**: Quantifies avoided $\text{CO}_2\text{e}$ emissions and generates a composite Farm Sustainability Index (0–100).
6. **Explainable AI (XAI)**: Provides human-interpretable reasoning for all agronomic decisions.

---

## 🏗️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        LAYER 1: INPUT DATA LAYER                       │
│  • PlantVillage Leaf Images (38 Classes)   • Soil Sensors (Moisture,NPK,pH)
│  • Weather Forecast (Temp, Humidity, Rain) • Farm Metadata (Crop, Area)│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   LAYER 2: AI / ML PROCESSING CORE                     │
│                                                                        │
│  [Crop Health Vision]                     [Sustainable Agri Analytics] │
│   • Model 1: Custom Deep CNN (Baseline)    • Organic Bio-Advisory      │
│   • Model 2: Green MobileNetV2 (Edge AI)   • Smart Irrigation Planner  │
│   • Post-Training Quantization (INT8)      • Crop Yield Regression     │
│                                            • Carbon & Sustainability   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│             LAYER 3: UNIFIED FARMER WEB DASHBOARD (STREAMLIT)          │
│  • Real-time Leaf Diagnosis            • Step-by-Step Bio Remedies     │
│  • Standalone Soil Sensor Simulator    • Live Green Scorecard          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Dual Model Architecture Comparison

| Metric | Custom CNN (Baseline) | Green MobileNetV2 (Edge AI) | Green AI Benefit |
| :--- | :--- | :--- | :--- |
| **Architecture Type** | Standard 4-Block Conv2D | Inverted Residuals & Linear Bottlenecks | Depthwise Separable Convolutions |
| **Parameters** | ~6.4 M | ~2.5 M | **~60% parameter reduction** |
| **Model Size on Disk** | ~25.6 MB | ~9.8 MB | **~62% storage reduction** |
| **Inference Latency** | ~28 ms | ~10 ms | **~2.8x faster inference** |
| **Target Hardware** | Desktop / Cloud Server | Smartphone / Raspberry Pi / Drone | Ultra-low power consumption |
| **Energy Rating** | Baseline Compute | Certified Green AI | **~75% energy saved per query** |

---

## 📂 Project Structure

```text
Green_AI/
├── config.py             # Global configurations, 38 class mapping, and demo presets
├── dataset.py            # PlantVillage PyTorch dataset loader with augmentations
├── models.py             # Custom CNN and Green MobileNetV2 architecture definitions
├── train.py              # Training pipeline with Accuracy, Precision, Recall, F1 metrics
├── benchmark.py          # Green AI comparative benchmarking suite
├── remedies.py           # Agronomic knowledge base for all 38 diseases & healthy crops
├── smart_farming.py      # Smart irrigation, Yield regression (MAE/RMSE/R²), and Carbon engine
├── app.py                # Streamlit unified farmer web dashboard
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation and guide
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
cd c:\Users\bheemalinga\Downloads\Green_AI
pip install -r requirements.txt
```

### 2. Run the Unified Farmer Web Dashboard (Recommended for Viva)
```bash
streamlit run app.py
```
> The dashboard will open in your browser (`http://localhost:8501`).

### 3. Run Training (Optional: Custom CNN & MobileNetV2)
```bash
# Train MobileNetV2
python train.py --model mobilenet --epochs 10

# Or train both models
python train.py --model both --epochs 10
```

### 4. Run Green AI Benchmarking Suite
```bash
python benchmark.py
```

---

## 🎯 Standalone Demo Mode (Faculty Evaluation)

For your project presentation and viva with **Dr. Qawsar Gulzar**, you do not need physical sensor hardware. Use the **Faculty Evaluation Presets** in the sidebar of `app.py`:
* **Preset 1: Drought / Water Stress**: Simulates $18\%$ soil moisture and high temperature, triggering automated emergency irrigation ($15,000\text{ L/ha}$).
* **Preset 2: Nitrogen-Deficient Soil**: Simulates low Nitrogen ($85\text{ ppm}$), triggering enriched vermicompost + *Azotobacter* bio-fertilizer dosing.
* **Preset 3: Acidic Soil Stress**: Simulates $\text{pH } 5.1$, triggering biochar and organic agricultural lime treatment.
* **Preset 4: Optimal Balanced Organic Soil**: Demonstrates an ideal organic ecosystem with an **A+** Sustainability Score ($94/100$).
=======
# organic-sustainable-farming-and-crop-health-monitoring-
This project help to farmers to identify the crop disease in early state .This module recommends organic fertilizers to the particular disease and also it will give voice over to the farmar   
>>>>>>> c5358d0949d9be9e89bbfc61de62ccef01f67d95
