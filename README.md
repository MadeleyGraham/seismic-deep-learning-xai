# Deep Learning Model with Explainable AI (XAI) for Seismological Event Prediction and P-Wave Detection

## 📌 Project Overview
This repository contains the research, architecture, and signal processing pipelines developed for my undergraduate thesis at the **National Center for Seismological Research (CENAIS)**. The goal is to automate seismic phase detection and event prediction using Deep Learning, incorporating **Explainable AI (XAI)** methods to interpret and validate the model's decisions. ## 🎯 The Problem
* **Context:** Computational seismology faces the challenge of processing large volumes of seismic signals with speed and accuracy. * **The Gap:** Traditional event detection algorithms, such as **STA/LTA** (Short-Time Average / Long-Time Average), show limitations under low signal-to-noise ratio (SNR) conditions. * **The Solution:** Implementing deep neural networks capable of filtering noise and identifying P-wave arrivals autonomously, combined with XAI techniques to ensure seismologists can trust and interpret the model's outputs. ## 🏗️ Methodology & Data Pipeline
1. **Data Source:** Seismic data stream from the **Río Carpintero Station (RCC)** in Cuba. 2. **Signal Preprocessing:** Implementing digital filtering, normalization, and windowing techniques on raw seismic waveforms to prepare them for neural network consumption. 3. **Model Exploration:** Training and evaluating neural network architectures optimized for time-series classification and phase detection. 4. **Explainability (XAI):** Applying interpretation methodologies (such as mapping wave triggers) to explain why the model predicts a specific P-wave arrival. ## 📊 Evaluation Metrics
To ensure scientific and mathematical rigor, the models are evaluated using:
* **Classification:** F1-Score, Precision, and Recall to handle class imbalance in seismic events.
* **Detection Accuracy:** Arrival time residuals (difference in seconds between manual picking and model prediction).

## 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** ObsPy (Seismological data management), PyTorch / TensorFlow, NumPy, SciPy, Matplotlib
* **Infrastructure:** Trained via Google Colab / Remote Research Centers; managed locally via Termux CLI.

## 📈 Current Status & Roadmap
- [x] Literature review & formal problem definition.
- [x] Seismic signal preprocessing pipeline implementation for the RCC Station dataset. - [/] Neural network architecture exploration & initial training phases. - [ ] XAI framework integration for model interpretability. - [ ] Final evaluation, thesis defense, and publication of results.

