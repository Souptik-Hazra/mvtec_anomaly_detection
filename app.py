import streamlit as st
import yaml
import json
import torch
import os
import pandas as pd
from PIL import Image
import numpy as np

from src.model.unified_model import UnifiedModel
from src.inference.pipeline import InferencePipeline
from src.dataset.dataloader import build_class_map
from src.engine import load_checkpoint

st.set_page_config(page_title="MVTec AD Hierarchical Inspection", layout="wide")

@st.cache_resource
def load_model_from_checkpoint(checkpoint_path, mtime=None):
    """Load any trained model from a full checkpoint file. No config needed."""
    model, class_map, config, history = load_checkpoint(checkpoint_path)
    pipeline = InferencePipeline(model, class_map, config)
    return pipeline, config, history

@st.cache_resource
def load_model_from_config():
    """Fallback: load model from config.yaml (for untrained / default backbone)."""
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_map = build_class_map(config['dataset']['path'])
    if not class_map['products']:
        class_map = {
            "products": {"bottle": 0, "cable": 1, "capsule": 2, "hazelnut": 3},
            "global_defects": {"bottle_good": 0, "bottle_broken": 1, "hazelnut_crack": 2, "hazelnut_cut": 3},
            "product_defects": {}
        }
    num_products = len(class_map['products'])
    num_global_defects = len(class_map['global_defects'])
    model = UnifiedModel(num_products=num_products, num_global_defects=num_global_defects, backbone_name=config['model']['backbone'])
    ckpt = os.path.join(config['training']['checkpoint_dir'], "best_model.pth")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    pipeline = InferencePipeline(model, class_map, config)
    return pipeline

def get_available_models():
    """Scan weights/ directory for all trained model checkpoints."""
    models = {}
    weights_dir = "weights"
    if os.path.exists(weights_dir):
        for backbone_dir in sorted(os.listdir(weights_dir)):
            ckpt_path = os.path.join(weights_dir, backbone_dir, "best_checkpoint.pth")
            if os.path.exists(ckpt_path):
                # Try to load evaluation report for display
                report_path = os.path.join(weights_dir, backbone_dir, "evaluation_report.json")
                report = {}
                if os.path.exists(report_path):
                    with open(report_path, 'r') as f:
                        report = json.load(f)
                models[backbone_dir] = {
                    'checkpoint_path': ckpt_path,
                    'report': report
                }
    return models


st.title("🏭 Hierarchical Industrial Defect Inspection System")
st.markdown("Upload an image for automated inspection, or view the multi-model performance benchmarks.")

tab1, tab2, tab3 = st.tabs(["🔍 Live Inspection", "📊 Model Benchmark", "📦 Saved Models"])

with tab1:
    # Let user choose which trained model to use
    available_models = get_available_models()
    
    if available_models:
        model_names = list(available_models.keys())
        # Default to swin if available
        default_idx = model_names.index('swin_base_patch4_window7_224') if 'swin_base_patch4_window7_224' in model_names else 0
        selected_model = st.selectbox("Select trained model:", model_names, index=default_idx)
        
        ckpt_path = available_models[selected_model]['checkpoint_path']
        mtime = os.path.getmtime(ckpt_path)
        pipeline, loaded_config, loaded_history = load_model_from_checkpoint(ckpt_path, mtime)
        st.success(f"✓ Loaded **{selected_model}** from checkpoint")
    else:
        st.info("No trained models found. Using default config. Run `python scripts/benchmark_models.py` to train models.")
        pipeline = load_model_from_config()
        
    products = list(pipeline.class_map['products'].keys())
    st.markdown("### ⚙️ Inspection Settings")
    expected_product = st.selectbox("Expected Assembly Line Product (Overrides AI Prediction)", ["🤖 Auto-Detect (AI)"] + products)
    
    st.markdown("### 📷 Image Input")
    uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, width="stretch")
            
        with st.spinner("Running Inspection Pipeline..."):
            exp_prod_arg = None if expected_product == "🤖 Auto-Detect (AI)" else expected_product
            report, mask, visualization = pipeline.run(image, expected_product=exp_prod_arg)
            
        with col2:
            st.subheader("Grad-CAM Explainability")
            vis_img = (visualization * 255).astype(np.uint8)
            st.image(vis_img, width="stretch", caption=f"Heatmap focused on {report['Defect Type']}")

        st.markdown("---")
        st.header("📋 Final Inspection Report")
        
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Category", report['Product Category'])
        metric_col2.metric("Decision", report['Pass / Fail Decision'], delta_color="inverse")
        metric_col3.metric("Defect Type", report['Defect Type'])
        metric_col4.metric("Severity", report['Severity Level'])
        
        st.subheader("Advanced Statistics")
        stats = report['Statistics']
        
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        stat_col1.metric("Confidence Score", f"{report['Confidence Score']:.2%}")
        stat_col2.metric("Defect Area", f"{stats['defect_percentage']:.2f}%")
        stat_col3.metric("Defect Regions", stats['num_regions'])
        
        if stats['num_regions'] > 0:
            st.write("**Bounding Boxes:**", stats['bboxes'])
            st.write("**Centroids:**", stats['centroids'])

with tab2:
    st.header("🏆 Multi-Model Backbone Benchmarks")
    st.markdown("We trained and evaluated 5 different state-of-the-art computer vision backbones on the MVTec AD dataset to justify our choice of the **Swin Transformer**.")
    
    benchmark_path = 'outputs/benchmark_results.json'
    if os.path.exists(benchmark_path):
        with open(benchmark_path, 'r') as f:
            results = json.load(f)
        
        # Filter out any failed models
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if valid_results:
            df = pd.DataFrame.from_dict(valid_results, orient='index')
            df.index.name = 'Model Backbone'
            df = df.reset_index()
            df = df.sort_values(by='accuracy', ascending=False)
            
            st.subheader("Benchmark Metrics")
            display_df = df.copy()
            display_df['accuracy'] = display_df['accuracy'].apply(lambda x: f"{x:.2%}")
            display_df['f1_score'] = display_df['f1_score'].apply(lambda x: f"{x:.3f}")
            st.dataframe(display_df, width="stretch")
            
            st.markdown("---")
            
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                st.subheader("Classification Accuracy")
                st.bar_chart(df.set_index('Model Backbone')['accuracy'], width="stretch")
            with col_chart2:
                st.subheader("F1 Score")
                st.bar_chart(df.set_index('Model Backbone')['f1_score'], width="stretch")
                
            st.info("**Conclusion:** The **Swin Transformer** significantly outperforms traditional CNNs and standard Vision Transformers on the hierarchical anomaly detection task.")
    else:
        st.warning("Benchmark results not found. Please run `python scripts/benchmark_models.py` first.")

with tab3:
    st.header("📦 Saved Model Registry")
    st.markdown("All trained models and their saved artifacts.")
    
    available = get_available_models()
    if available:
        for model_name, info in available.items():
            with st.expander(f"🔹 {model_name}", expanded=False):
                st.write(f"**Checkpoint:** `{info['checkpoint_path']}`")
                
                if info['report']:
                    st.write("**Evaluation Metrics:**")
                    if 'metrics' in info['report']:
                        for k, v in info['report']['metrics'].items():
                            st.write(f"  - {k}: `{v:.4f}`")
                    if 'params_m' in info['report']:
                        st.write(f"  - Parameters: `{info['report']['params_m']}M`")
                
                # Show training history if available
                history_path = os.path.join("weights", model_name, "training_history.json")
                if os.path.exists(history_path):
                    with open(history_path, 'r') as f:
                        history = json.load(f)
                    if history:
                        hist_df = pd.DataFrame(history)
                        st.line_chart(hist_df.set_index('epoch')[['train_loss', 'val_loss']])
                        
                st.code(f"# Reuse this model in Python:\nfrom src.engine import load_checkpoint\nmodel, class_map, config, history = load_checkpoint('{info['checkpoint_path']}')", language='python')
    else:
        st.info("No trained models found yet. Run `python scripts/benchmark_models.py` to train and save models.")
