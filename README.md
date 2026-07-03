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


### 📊 Rigorous Evaluation Metrics

Para garantizar la precisión estadística ante el desbalance crítico de clases (los sismos son eventos raros dentro del ruido continuo de la estación), el rendimiento del pipeline se evalúa mediante los siguientes modelos matemáticos:

*   **Arrival Time Residuals ($\Delta t$):** El error absoluto en el dominio del tiempo medido en segundos entre el picado manual del analista experto ($t_{\text{manual}}$) y la inferencia temporal del modelo ($t_{\text{model}}$):

$$\Delta t = |t_{\text{manual}} - t_{\text{model}}|$$

*   **Robustness Metrics:** Dado el alto nivel de ruido, se mapea la media armónica entre la precisión y la exhaustividad mediante la métrica $F_1\text{-Score}$:

$$\text{Precision} = \frac{TP}{TP + FP} \quad , \quad \text{Recall} = \frac{TP}{TP + FN}$$

$$F_1\text{-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

```markdown
---

## 🛠️ Tech Stack & Workflow
*   **Language:** Python 3.10+
*   **Domain Libraries:** `ObsPy` (Seismological data standard architecture)
*   **Deep Learning Framework:** `PyTorch` / `TensorFlow`
*   **Scientific Stack:** `NumPy`, `SciPy`, `Matplotlib`
*   **Infrastructure:** Distributed computing via Google Colab for GPU-accelerated training; local repository management and code modularization executed via Termux CLI and Pydroid 3.

---

## 📈 Current Status & Roadmap
- [x] Literature review & formal problem definition.
- [x] Seismic signal preprocessing pipeline implementation for the RCC Station dataset.
- [ ] Neural network architecture exploration & initial training phases (Current Sprint).
- [ ] XAI framework integration for model interpretability.
- [ ] Final evaluation, thesis defense, and publication of results.