import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predictor import load_predictor
from inference.adaptive_predictor import AdaptiveSTEGOPredictor
from models.stego_adaptive import STEGOAdaptive
from torchvision import transforms

# Try to import YOLO
try:
    from utils.yolo_detector import load_yolo_detector
    YOLO_AVAILABLE = True
except:
    YOLO_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="STEGO++ Demo",
    page_icon="🧠",
    layout="wide"
)

# Title
st.title("🎯 STEGO++ Self-Supervised Semantic Segmentation")
st.markdown("""
### 🚀 Universal Image Segmentation + Object Detection

✅ **Semantic Segmentation** (STEGO) - Pixel-level labeling  
✅ **Object Detection** (YOLO) - Bounding boxes with 80 object classes  
✅ **Cross-domain** - Works on streets, satellites, MRI
""")

# Sidebar
st.sidebar.header("⚙️ Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Segmentation Model",
    ["adaptive_content", "adaptive", "fixed"],
    format_func=lambda x: {
        "adaptive_content": "🔥 Adaptive (Variable Segments)",
        "adaptive": "STEGO Adaptive (Fixed 27)",
        "fixed": "STEGO Fixed"
    }[x]
)

# Domain
domain = 'auto'
if model_type == 'adaptive':
    domain = st.sidebar.selectbox(
        "Domain",
        ["auto", "cityscapes", "deepglobe", "brats"],
        format_func=lambda x: {"auto": "Auto-detect", "cityscapes": "Street", "deepglobe": "Satellite", "brats": "MRI"}[x]
    )

# Checkpoint
checkpoint_dir = "checkpoints"
checkpoint_path = None
if os.path.exists(checkpoint_dir):
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    if checkpoints:
        checkpoint_file = st.sidebar.selectbox("Checkpoint", checkpoints)
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)

# Detection mode
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Object Detection")

if YOLO_AVAILABLE:
    detection_mode = st.sidebar.radio(
        "Method",
        ["YOLOv8 (Recommended)", "Disabled"],
        help="YOLOv8: State-of-the-art detection (80 classes)"
    )
    
    if detection_mode == "YOLOv8 (Recommended)":
        yolo_model_size = st.sidebar.selectbox(
            "Model Size",
            ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
            index=2,
            format_func=lambda x: {
                "yolov8n": "Nano (Fastest)",
                "yolov8s": "Small (Fast)",
                "yolov8m": "Medium (Balanced)",
                "yolov8l": "Large (Accurate)",
                "yolov8x": "Extra (Most Accurate)"
            }[x]
        )
else:
    detection_mode = "Disabled"
    yolo_model_size = "yolov8m"
    st.sidebar.warning("⚠️ YOLO not available")
    st.sidebar.code("pip install ultralytics")

if detection_mode != "Disabled":
    min_confidence = st.sidebar.slider("Min Confidence", 0.0, 1.0, 0.15, step=0.05, help="Lower = more objects detected")
    max_detections = st.sidebar.slider("Max Detections", 10, 500, 300, step=10)

# Load models
@st.cache_resource
def load_seg_model(model_type, checkpoint_path, domain):
    if model_type == 'adaptive_content':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = STEGOAdaptive(img_size=224)
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        return AdaptiveSTEGOPredictor(model, device=device)
    else:
        predictor = load_predictor(model_type=model_type, checkpoint_path=checkpoint_path, img_size=224)
        predictor.domain = domain
        return predictor

@st.cache_resource
def load_yolo(model_size):
    return load_yolo_detector(model_size=model_size)

predictor = load_seg_model(model_type, checkpoint_path, domain)
yolo_detector = None
if detection_mode == "YOLOv8 (Recommended)":
    yolo_detector = load_yolo(yolo_model_size)

# Main interface
col1, col2 = st.columns([1, 1])

with col1:
    st.header("Input")
    
    # Tab for upload or browse
    tab1, tab2 = st.tabs(["📤 Upload Image", "📁 Browse Test Images"])
    
    uploaded_file = None
    
    with tab1:
        uploaded_file = st.file_uploader("Upload Image", type=['png', 'jpg', 'jpeg'], label_visibility="collapsed")
    
    with tab2:
        st.write("Select from test datasets:")
        
        # Collect all test images
        test_images = []
        
        # Cityscapes
        cityscapes_dir = "dataset/cityscapes dataset/val/img"
        if os.path.exists(cityscapes_dir):
            cityscapes_imgs = [os.path.join(cityscapes_dir, f) for f in os.listdir(cityscapes_dir) if f.endswith('.png')][:20]
            test_images.extend([("Cityscapes", img) for img in cityscapes_imgs])
        
        # DeepGlobe
        deepglobe_dir = "dataset/DeepGlobe Road Extraction/test"
        if os.path.exists(deepglobe_dir):
            deepglobe_imgs = [os.path.join(deepglobe_dir, f) for f in os.listdir(deepglobe_dir) if f.endswith('_sat.jpg')][:20]
            test_images.extend([("DeepGlobe", img) for img in deepglobe_imgs])
        
        # BraTS
        brats_dir = "dataset/Brain Tumor MRI/Training"
        if os.path.exists(brats_dir):
            for subdir in os.listdir(brats_dir)[:2]:
                subdir_path = os.path.join(brats_dir, subdir)
                if os.path.isdir(subdir_path):
                    brats_imgs = [os.path.join(subdir_path, f) for f in os.listdir(subdir_path) if f.endswith('.jpg')][:10]
                    test_images.extend([("BraTS", img) for img in brats_imgs])
        
        if test_images:
            # Create selection
            image_options = [f"{dataset}: {os.path.basename(path)}" for dataset, path in test_images]
            selected_idx = st.selectbox("Select test image", range(len(image_options)), format_func=lambda x: image_options[x])
            
            if st.button("Load Selected Image"):
                uploaded_file = test_images[selected_idx][1]
        else:
            st.warning("No test images found in datasets")

with col2:
    st.header("Results")
    
    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert('RGB')
            
            with col1:
                st.image(image, use_container_width=True)
            
            # Segmentation
            with st.spinner("🔍 Segmenting..."):
                if model_type == 'adaptive_content':
                    # Adaptive content-based segmentation
                    transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    img_tensor = transform(image).unsqueeze(0)
                    segments, n_segments = predictor.predict(img_tensor, image, n_segments=25)
                    colored_mask = predictor.visualize(segments, n_segments)
                    
                    result = {
                        'segmentation_mask': segments,
                        'colored_mask': colored_mask,
                        'n_clusters': n_segments,
                        'crf_used': False,
                        'domain': 'adaptive',
                        'semantic_labels': None
                    }
                else:
                    result = predictor.segment_image(image, use_crf=True)
            
            if result.get('crf_used'):
                st.success("✅ CRF edge refinement applied")
            elif model_type == 'adaptive_content':
                st.success(f"✅ Adaptive segmentation: {result['n_clusters']} segments detected")
            else:
                st.info("ℹ️ Using median filter")
            
            # Detection
            detections = []
            if detection_mode == "YOLOv8 (Recommended)" and yolo_detector:
                with st.spinner("🎯 Detecting objects with YOLOv8..."):
                    detections = yolo_detector.detect(
                        image, 
                        conf_threshold=min_confidence,
                        max_det=max_detections
                    )
                    st.info(f"💡 Detected {len(detections)} objects with confidence ≥ {min_confidence:.0%}. Lower confidence threshold to detect more objects.")
            
            # Display
            with col2:
                # Create better overlay with alpha blending
                img_array = np.array(image)
                colored_mask = result['colored_mask']
                
                # Ensure same size
                if img_array.shape[:2] != colored_mask.shape[:2]:
                    colored_mask_pil = Image.fromarray(colored_mask.astype('uint8'))
                    colored_mask_pil = colored_mask_pil.resize((img_array.shape[1], img_array.shape[0]), Image.NEAREST)
                    colored_mask = np.array(colored_mask_pil)
                
                # Alpha blending: 60% original + 40% segmentation
                overlay = (0.6 * img_array + 0.4 * colored_mask).astype('uint8')
                
                st.image(overlay, caption=f"Segmentation Overlay ({result['n_clusters']} regions)", use_container_width=True)
                
                # Show pure segmentation mask
                with st.expander("🎨 View Pure Segmentation Mask"):
                    st.image(colored_mask, caption="Pure Segmentation (Edge-Refined)", use_container_width=True)
                
                if detections:
                    bbox_image = yolo_detector.draw_detections(image, detections)
                    st.image(bbox_image, caption=f"Detection ({len(detections)} objects)", use_container_width=True)
            
            # Stats
            st.subheader("📊 Results")
            
            if detections:
                col3, col4, col5 = st.columns(3)
                with col3:
                    st.metric("Objects Detected", len(detections))
                with col4:
                    st.metric("Clusters", result['n_clusters'])
                with col5:
                    avg_conf = sum(d['confidence'] for d in detections) / len(detections)
                    st.metric("Avg Confidence", f"{avg_conf:.0%}")
                
                # Detailed statistics
                st.subheader("📊 Detection Statistics")
                stats = yolo_detector.get_detailed_summary(detections)
                
                col_stat1, col_stat2, col_stat3 = st.columns(3)
                with col_stat1:
                    st.metric("Total Objects", stats['total_objects'])
                    st.metric("Unique Classes", len(stats['by_class']))
                with col_stat2:
                    if stats['largest_object']:
                        st.metric(
                            "Largest Object", 
                            stats['largest_object']['label'],
                            f"{stats['largest_object']['area']:,} px²"
                        )
                with col_stat3:
                    if stats['smallest_object']:
                        st.metric(
                            "Smallest Object",
                            stats['smallest_object']['label'],
                            f"{stats['smallest_object']['area']:,} px²"
                        )
                
                # Detection table
                st.subheader("🎯 Detected Objects")
                summary = stats['by_class']
                import pandas as pd
                df = pd.DataFrame([{"Object": k, "Count": v} for k, v in summary.items()])
                df = df.sort_values('Count', ascending=False)
                st.dataframe(df, use_container_width=True, hide_index=True)
                
                # Details
                with st.expander("🔍 View All Detections (Detailed)"):
                    det_df = pd.DataFrame([
                        {
                            "ID": i+1,
                            "Label": d['label'],
                            "Confidence": f"{d['confidence']:.0%}",
                            "BBox": f"({d['bbox'][0]}, {d['bbox'][1]}, {d['bbox'][2]}, {d['bbox'][3]})",
                            "Center": f"({d['center'][0]}, {d['center'][1]})",
                            "Size": f"{d['width']}×{d['height']}",
                            "Area": f"{d['area']:,} px²"
                        }
                        for i, d in enumerate(detections)
                    ])
                    st.dataframe(det_df, use_container_width=True, hide_index=True)
            else:
                st.metric("Clusters", result['n_clusters'])
            
            # Semantic labels with color legend
            if result.get('semantic_labels'):
                st.subheader("🎨 Color Legend - Semantic Categories")
                mask = result['segmentation_mask']
                unique_labels, counts = np.unique(mask, return_counts=True)
                
                # Create color legend
                import matplotlib.pyplot as plt
                import matplotlib.patches as mpatches
                
                fig, ax = plt.subplots(figsize=(10, max(3, len(unique_labels) * 0.4)))
                ax.axis('off')
                
                # Get colormap
                cmap = plt.cm.get_cmap('tab20', result['n_clusters'])
                
                # Create legend patches
                legend_elements = []
                for cluster_id in unique_labels:
                    color = cmap(cluster_id / result['n_clusters'])[:3]
                    label_name = result['semantic_labels'].get(cluster_id, f"Cluster {cluster_id}")
                    pixel_count = int(counts[list(unique_labels).index(cluster_id)])
                    percentage = 100 * pixel_count / mask.size
                    
                    patch = mpatches.Patch(
                        color=color, 
                        label=f"{label_name}: {pixel_count:,} pixels ({percentage:.1f}%)"
                    )
                    legend_elements.append(patch)
                
                ax.legend(handles=legend_elements, loc='center', fontsize=10, frameon=False)
                st.pyplot(fig)
                plt.close()
                
                # Also show as table
                with st.expander("📊 View as Table"):
                    import pandas as pd
                    labels_df = pd.DataFrame([
                        {
                            "Cluster": k, 
                            "Label": v, 
                            "Pixels": int(counts[list(unique_labels).index(k)]),
                            "Percentage": f"{100 * counts[list(unique_labels).index(k)] / mask.size:.1f}%"
                        } 
                        for k, v in result['semantic_labels'].items()
                    ])
                    st.dataframe(labels_df, use_container_width=True, hide_index=True)
            
        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)

# Info
st.markdown("---")
st.markdown("""
### 🎓 Project: Self-Supervised Cross-Domain Semantic Segmentation

**Features:**
- ✅ STEGO Baseline & STEGO++ implementations
- ✅ Cross-domain: Cityscapes, DeepGlobe, BraTS
- ✅ Semantic segmentation with adaptive clustering
- ✅ Object detection with YOLOv5 (80 classes)
- ✅ Real-time inference (100+ FPS)

**Models:**
- **STEGO Adaptive**: Domain-aware segmentation with semantic labels
- **YOLOv8**: State-of-the-art object detector (80 COCO classes)
  - Nano/Small: Fast inference (~50-100 FPS)
  - Medium: Balanced speed/accuracy (~30-50 FPS)
  - Large/Extra: Maximum accuracy (~10-30 FPS)
""")
