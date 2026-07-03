# Deep Learning Model with Explainable AI (XAI) for Seismological Event Prediction and P-Wave Detection

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ObsPy](https://img.shields.io/badge/ObsPy-Seismology-green.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

## 📌 Project Overview
This repository contains the production-ready research, deep neural network architectures, and digital signal processing pipelines developed for my undergraduate thesis at the **National Center for Seismological Research (CENAIS)**. 

The core objective is to automate high-precision seismic phase picking and real-time event prediction by deploying Deep Learning models, incorporating **Explainable AI (XAI)** methodologies to break the "black-box" paradigm and validate the network's decision-making process for operational seismologists.

---

## 🎯 The Problem & Engineering Challenge
*   **The Context:** Modern computational seismology demands real-time processing of massive, continuous waveform streams with sub-second accuracy.
*   **The Gap:** Traditional threshold-based trigger algorithms, specifically **STA/LTA** (Short-Time Average / Long-Time Average), degrade drastically under low Signal-to-Noise Ratio (SNR) conditions, leading to unacceptable rates of false positives and missed micro-seismic events.
*   **The Solution:** An end-to-end deep neural pipeline that filters high-frequency noise and maps P-wave arrivals autonomously. By embedding feature-attribution XAI frameworks, we map the specific wave triggers, ensuring the outputs are fully interpretable and auditable by domain experts.

---

## 🏗️ Methodology & Data Pipeline
1.  **Data Ingestion:** Continuous streaming of seismic data from the **Río Carpintero Station (RCC)** in Cuba, handled via `ObsPy` to stream MiniSEED/SAC formats.
2.  **Signal Preprocessing:** Real-time digital filtering (Bandpass Butterworth), data normalization, and sliding-window segmentation optimized to prevent memory allocation (OOM) bottlenecks.
3.  **Model Exploration:** Engineering and benchmarking 1D Convolutional Neural Networks (1D-CNNs) and recurrent blocks optimized for time-series feature extraction.
4.  **Explainability (XAI):** Implementing attribution algorithms (such as Integrated Gradients or Layer-wise Relevance Propagation) to visually isolate the exact milliseconds that triggered the P-wave classification.

---

## 📊 Rigorous Evaluation Metrics
To guarantee statistical precision given the critical class imbalance (seismic events are rare within continuous station noise), the pipeline's performance is evaluated using the following mathematical definitions:

*   **Arrival Time Residuals ($\Delta t$):** The absolute time-domain error measured in seconds between the expert analyst's manual pick ($t_{\text{manual}}$) and the model's temporal inference ($t_{\text{model}}$):

$$
\Delta t = |t_{\text{manual}} - t_{\text{model}}|
$$

*   **Robustness Metrics:** The harmonic mean between precision and recall is mapped via the $F_1\text{-Score}$ to ensure high sensitivity without exploding false alarms:

$$
\text{Precision} = \frac{TP}{TP + FP} \quad , \quad \text{Recall} = \frac{TP}{TP + FN}
$$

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
│   ├── model.py           # PyTorch architecture definitions
│   ├── interpretability.py# XAI mapping and attribution generators
│   └── train.py           # Training loops, loss computation, and checkpointing
├── README.md              # Project documentation
└── requirements.txt       # Production dependencies
