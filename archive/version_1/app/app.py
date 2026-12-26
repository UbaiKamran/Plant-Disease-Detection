# -*- coding: utf-8 -*-
import os
import json
import joblib
import numpy as np
import cv2
import matplotlib.pyplot as plt
import gradio as gr
from feature_extraction import extract_features_from_image, remove_background

# 1. Resolve relative directory references
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, "best_model_proba.joblib")
ENCODER_PATH = os.path.join(CURRENT_DIR, "label_encoder.joblib")
COLUMNS_PATH = os.path.join(CURRENT_DIR, "feature_columns.json")

# 2. Load model and label structure assets
model = joblib.load(MODEL_PATH)
le = joblib.load(ENCODER_PATH)
with open(COLUMNS_PATH, "r") as f:
    feature_cols = json.load(f)

# Class specific practical treatment dictionary
TREATMENT_TIPS = {
    'Potato___Early_blight': "Potato Early Blight: Apply copper fungicides immediately. Clear old crop residues to prevent spore persistence.",
    'Potato___Late_blight': "Potato Late Blight: Highly destructive! Remove infected plants and treat remaining patch with chlorothalonil immediately.",
    'Potato___healthy': "Potato Healthy Leaf: Good condition. Maintain standard watering and trace soil nutrient cycles.",
    'Tomato_Bacterial_spot': "Tomato Bacterial Spot: Apply copper-based sprays. Avoid overhead irrigation and work only when leaves are dry.",
    'Tomato_Early_blight': "Tomato Early Blight: Prune lower leaves to improve airflow. Treat with copper-based organic fungicides.",
    'Tomato_Late_blight': "Tomato Late Blight: Destructive fungus! Treat with copper fungicides; destroy severely infested plants.",
    'Tomato_Leaf_Mold': "Tomato Leaf Mold: Increase air circulation, decrease humidity levels, and apply calcium-rich spray controls.",
    'Tomato_Septoria_leaf_spot': "Tomato Septoria Leaf Spot: Clean debris and apply fungicide sprays containing chlorothalonil or copper.",
    'Tomato_Spider_mites_Two_spotted_spider_mite': "Tomato Spider Mites: Spray undersides of leaves with insecticidal soap or neem oil formulation.",
    'Tomato__Target_Spot': "Tomato Target Spot: Remove damaged foliage. Spray with appropriate agricultural fungicides as needed.",
    'Tomato__Tomato_YellowLeaf__Curl_Virus': "Tomato Yellow Leaf Curl Virus: Transmitted by whiteflies. Isolate infected plants and spray with neem oil or systemic insecticides.",
    'Tomato__Tomato_mosaic_virus': "Tomato Mosaic Virus: Highly contagious! No cure. Uproot and burn infected plants. Disinfect gardening tools immediately.",
    'Tomato_healthy': "Tomato Healthy Leaf: Leaf looks excellent. Protect from high afternoon sun and continue routine watering."
}

def predict_leaf(image):
    if image is None:
        return None, None, "Please upload a valid image.", None
    
    try:
        # Write temporary file locally to process extraction via file path
        temp_path = os.path.join(CURRENT_DIR, "temp_predict_image.jpg")
        # Convert RGB back to BGR for OpenCV extraction compatibility
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(temp_path, img_bgr)
        
        # Extract Handcrafted Features
        feats = extract_features_from_image(temp_path, use_mask=False)
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        if feats is None:
            return None, None, "Error processing image parsing.", None
            
        # Convert feature dictionary to scaled array inputs matching baseline columns
        input_vector = np.array([feats[col] for col in feature_cols]).reshape(1, -1)
        
        # Retrieve class probability estimates
        probs = model.predict_proba(input_vector)[0]
        top_3_indices = np.argsort(probs)[::-1][:3]
        
        label_confidences = {}
        for idx in top_3_indices:
            class_name = le.classes_[idx]
            display_name = class_name.replace("___", " - ").replace("__", " - ").replace("_", " ")
            label_confidences[display_name] = float(probs[idx])
            
        top_class = le.classes_[top_3_indices[0]]
        top_prob = probs[top_3_indices[0]]
        
        # Generate Display Name
        formatted_top_class = top_class.replace("___", " - ").replace("__", " - ").replace("_", " ")
        
        # Warning if top prediction falls below threshold of 50%
        if top_prob < 0.5:
            treatment_info = f"⚠️ Warning: Model is not sure ({top_prob*100:.1f}% confidence). Try taking a clearer photo of a single leaf on a plain background.\n\nDefault Tip: " + TREATMENT_TIPS.get(top_class, "General maintenance recommendation.")
        else:
            treatment_info = f"**Diagnosis**: {formatted_top_class}\n\n**Treatment recommendation**: " + TREATMENT_TIPS.get(top_class, "General maintenance recommendation.")
            
        # Create preview of HSV mask
        resized_img = cv2.resize(img_bgr, (128, 128))
        mask, masked_img = remove_background(resized_img)
        masked_rgb = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)
        
        # Create dynamic Hue histogram plot
        hsv_full = cv2.cvtColor(resized_img, cv2.COLOR_BGR2HSV)
        hue_channel = hsv_full[:, :, 0].flatten()
        
        fig, ax = plt.subplots(figsize=(4, 2.5))
        ax.hist(hue_channel, bins=30, range=(0, 180), color='forestgreen', alpha=0.7)
        ax.set_title("Hue Channel Histogram", fontsize=9, fontweight='bold')
        ax.set_xlabel("Hue (0-180)", fontsize=8)
        ax.set_ylabel("Pixel Count", fontsize=8)
        ax.tick_params(labelsize=7)
        plt.tight_layout()
        
        hist_plot_path = os.path.join(CURRENT_DIR, "hue_histogram.png")
        plt.savefig(hist_plot_path, dpi=120)
        plt.close()
        
        return label_confidences, masked_rgb, treatment_info, hist_plot_path
    except Exception as e:
        return None, None, f"Error running inference: {str(e)}", None

# Render single-page custom Blocks CSS UI
with gr.Blocks(title="Plant Disease Diagnostics App") as demo:
    gr.Markdown("# Tomato & Potato Leaf Disease Diagnostics")
    gr.Markdown("Upload a plant leaf photograph to instantly analyze color-texture features using a pre-tuned SVM model.")
    
    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="numpy", label="Upload Leaf Image")
            predict_btn = gr.Button("Identify & Analyze", variant="primary")
            
            # Example list of images inside our examples folder
            examples_list = [
                os.path.join(CURRENT_DIR, "examples", f) 
                for f in os.listdir(os.path.join(CURRENT_DIR, "examples")) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ] if os.path.exists(os.path.join(CURRENT_DIR, "examples")) else []
            
            if examples_list:
                gr.Examples(examples=examples_list, inputs=img_input)
                
        with gr.Column(scale=1):
            output_label = gr.Label(num_top_classes=3, label="Prediction Probabilities")
            output_mask = gr.Image(label="HSV Segmentation Filter (128x128)")
            output_treatment = gr.Markdown(label="Treatment Advisory")
            output_hist = gr.Image(label="Hue Profile")
            
    predict_btn.click(
        fn=predict_leaf, 
        inputs=img_input, 
        outputs=[output_label, output_mask, output_treatment, output_hist]
    )
    
    gr.Markdown("**Disclaimer**: Trained on lab condition images (PlantVillage). Accuracy can be lower on field photos. Only tomato and potato leaves are supported.")

if __name__ == "__main__":
    demo.launch()
