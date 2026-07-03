# Deep Learning Model with Explainable AI (XAI) for Seismological Event Prediction and P-Wave Detection

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ObsPy](https://img.shields.io/badge/ObsPy-Seismology-green.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

## 📌 Project Overview
This repository contains the research, architecture, and signal processing pipelines developed for my undergraduate thesis at the **National Center for Seismological Research (CENAIS)**. The goal is to automate seismic phase detection and event prediction using Deep Learning, incorporating **Explainable AI (XAI)** methods to interpret and validate the model's decisions for operational seismologists.

---

## 🎯 The Problem & Engineering Challenge
*   **Context:** Modern computational seismology faces the challenge of processing massive volumes of continuous seismic signals with speed and sub-second accuracy.
*   **The Gap:** Traditional event detection algorithms, such as **STA/LTA** (Short-Time Average / Long-Time Average), degrade drastically under low Signal-to-Noise Ratio (SNR) conditions, leading to high false-alarm rates or missed micro-seismic events.
*   **The Solution:** Implementing deep neural networks capable of filtering noise and identifying P-wave arrivals autonomously, combined with XAI techniques to ensure seismologists can trust, audit, and interpret the model's outputs.

---

## 🏗️ Methodology & Data Pipeline
1.  **Data Source:** Seismic data stream from the **Río Carpintero Station (RCC)** in Cuba, handled via `ObsPy` to stream MiniSEED/SAC formats.
2.  **Signal Preprocessing:** Implementing digital filtering (Bandpass Butterworth), normalization, and sliding-window segmentation on raw seismic waveforms to prepare them for neural network consumption without causing memory allocation (OOM) bottlenecks.
3.  **Model Exploration:** Training and evaluating deep neural network architectures (such as 1D Convolutional Neural Networks) optimized for time-series classification and phase detection.
4.  **Explainability (XAI):** Applying interpretation methodologies (such as feature-attribution maps) to isolate and explain the exact milliseconds that trigger a specific P-wave arrival prediction.

---

## 📊 Rigorous Evaluation Metrics
To guarantee statistical precision given the critical class imbalance (seismic events are rare within continuous station noise), the pipeline's performance is evaluated using the following mathematical definitions:

### Arrival Time Residuals ($\Delta t$)
The absolute time-domain error measured in seconds between the expert analyst's manual pick ($t_{\text{manual}}$) and the model's temporal inference ($t_{\text{model}}$):

$$
\Delta t = |t_{\text{manual}} - t_{\text{model}}|
$$

### Robustness Metrics
The harmonic mean between precision and recall is mapped via the $F_1\text{-Score}$ to ensure high sensitivity without exploding false alarms.

**Precision and Recall:**

$$
\text{Precision} = \frac{TP}{TP + FP} \quad , \quad \text{Recall} = \frac{TP}{TP + FN}
$$

**F1-Score:**

$$
F_1\text{-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

---

## 📁 Repository Structure
```text
├── data/                  # Seismic traces pointers (.mseed, .sac) - [Git ignored]
├── notebooks/             # Heavy model training workflows (Google Colab)
├── src/                   # Core modular source code
│   ├── __init__.py
│   ├── data_loader.py     # ObsPy stream processing and lazy-loading batching
│   ├── model.py           # Neural network architecture definitions
│   ├── interpretability.py# XAI mapping and attribution generators
│   └── train.py           # Training loops, loss computation, and checkpointing
├── README.md              # Project documentation
└── requirements.txt       # Production dependencies
