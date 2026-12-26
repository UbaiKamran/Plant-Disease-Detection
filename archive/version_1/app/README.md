---
title: Plant Disease Classical ML App
emoji: 🌿
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
---

# Tomato & Potato Plant Disease Classifier

This application is a classical Machine Learning pipeline using an SVM with an RBF kernel trained on 78 handcrafted visual features (color statistics, GLCM, and LBP texture definitions) to classify tomato and potato leaves into 13 unique disease and health categories.

## Run Locally

1. Install Python 3.10 to 3.12 on your local computer.
2. Navigate to this directory in your command prompt or terminal.
3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use: venv\Scripts\activate
   ```
4. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the web server:
   ```bash
   python app.py
   ```
6. Open the local address displayed in your console to browse the application.
