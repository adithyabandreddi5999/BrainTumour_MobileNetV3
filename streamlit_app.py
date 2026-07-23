import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
import os

from train_mobilenet import FedViTCNN, Config

# Initialize configuration
cfg = Config()

st.set_page_config(
    page_title="FedViT-CNN Brain Tumor XAI",
    page_icon="🧠",
    layout="wide"
)

# -------------------------
# Load Model (Cached)
# -------------------------
@st.cache_resource
def load_model():
    model = FedViTCNN(num_classes=len(cfg.classes)).to(cfg.device)
    model_path = os.path.join(os.path.dirname(__file__), "best_fedvitcnn_mobilenet.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=cfg.device))
        model.eval()
        return model
    else:
        return None

model = load_model()

# -------------------------
# Image Transforms
# -------------------------
val_transforms = transforms.Compose([
    transforms.Resize((cfg.img_size, cfg.img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# -------------------------
# XAI Function
# -------------------------
def get_gradcam(image_tensor, original_image):
    model.eval()
    
    # Hooks
    cnn_gradients = []
    cnn_activations = []
    
    def save_gradient(module, grad_input, grad_output):
        cnn_gradients.append(grad_output[0])
        
    def save_activation(module, inp, out):
        cnn_activations.append(out)
        
    target_layer = model.cnn.blocks[-1]
    hook_f = target_layer.register_forward_hook(save_activation)
    hook_b = target_layer.register_full_backward_hook(save_gradient)
    
    # Disable inplace operations
    inplace_layers = []
    for m in model.modules():
        if hasattr(m, 'inplace') and m.inplace:
            m.inplace = False
            inplace_layers.append(m)
            
    # Forward pass
    output = model(image_tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    pred_class = output.argmax(dim=1).item()
    confidence = probs[0, pred_class].item() * 100
    
    # Backward pass
    model.zero_grad()
    class_loss = output[0, pred_class]
    class_loss.backward()
    
    # Restore inplace
    for m in inplace_layers:
        m.inplace = True
        
    # Remove hooks
    hook_f.remove()
    hook_b.remove()
    
    # Compute CAM
    gradients = cnn_gradients[0].cpu().data.numpy()[0]
    activations = cnn_activations[0].cpu().data.numpy()[0]
    
    weights = np.mean(gradients, axis=(1, 2))
    cam = np.zeros(activations.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * activations[i]
        
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (cfg.img_size, cfg.img_size))
    if np.max(cam) > 0:
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        
    heatmap_cnn = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_cnn = cv2.cvtColor(heatmap_cnn, cv2.COLOR_BGR2RGB)
    
    orig_img_np = np.array(original_image.resize((cfg.img_size, cfg.img_size)))
    alpha = 0.5
    overlay_cnn = cv2.addWeighted(orig_img_np, alpha, heatmap_cnn, 1 - alpha, 0)
    
    return orig_img_np, overlay_cnn, cfg.classes[pred_class], confidence

# -------------------------
# UI Layout
# -------------------------
st.title("🧠 FedViT-CNN: Brain Tumor Classification")
st.markdown("Upload an MRI scan to securely analyze the presence of a brain tumor. The AI provides a **Clinical Explainability Heatmap (Grad-CAM)** highlighting the focal regions driving its prediction.")

if model is None:
    st.error("Model weights not found. Please ensure training has completed and `best_fedvitcnn_mobilenet.pth` is in the directory.")
else:
    uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file).convert("RGB")
        img_tensor = val_transforms(image).unsqueeze(0).to(cfg.device)
        
        # Run XAI
        with st.spinner('Analyzing MRI scan...'):
            orig_np, overlay_np, pred_label, conf = get_gradcam(img_tensor, image)
            
        st.write("---")
        
        # Display Metrics
        col1, col2, col3 = st.columns(3)
        with col2:
            st.metric("Predicted Diagnosis", pred_label.upper())
        with col3:
            st.metric("AI Confidence", f"{conf:.2f}%")
            
        if pred_label == 'notumor':
            st.success(f"No tumor detected (Confidence: {conf:.2f}%)")
        else:
            st.error(f"Tumor detected: {pred_label.upper()} (Confidence: {conf:.2f}%)")
            
        st.write("---")
        
        # Display Images
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.subheader("Original MRI")
            st.image(orig_np, use_container_width=True)
            
        with col_img2:
            st.subheader("Grad-CAM XAI Heatmap")
            st.image(overlay_np, use_container_width=True)
            st.caption("🔴 Red regions represent critical focal areas driving the AI prediction.")
