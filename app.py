import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
import streamlit as st
import timm

# ==============================
# Configuration (inline)
# ==============================
class Config:
    classes = ['glioma', 'meningioma', 'pituitary', 'notumor']
    img_size = 224
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()

st.set_page_config(
    page_title="FedViT-CNN Brain Tumor XAI",
    page_icon="\U0001f9e0",
    layout="wide"
)

# ==============================
# Model Definition (inline)
# ==============================
class FedViTCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        # MobileNetV3-Small backbone
        self.cnn = timm.create_model('mobilenetv3_small_100', pretrained=False, num_classes=0)
        self.cnn_fc = nn.Linear(1024, 256)
        # ViT-Tiny backbone
        self.vit = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0)
        self.vit_fc = nn.Linear(192, 256)
        # Attention-Guided Feature Fusion
        self.attention_fusion = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        cnn_feat = self.cnn_fc(self.cnn(x))
        vit_feat = self.vit_fc(self.vit(x))
        combined = torch.cat((cnn_feat, vit_feat), dim=1)
        attn_weights = self.attention_fusion(combined)
        attended = combined * attn_weights
        return self.classifier(attended)

# ==============================
# Load Model (cached)
# ==============================
@st.cache_resource
def load_model():
    model = FedViTCNN(num_classes=len(cfg.classes)).to(cfg.device)
    model_path = os.path.join(os.path.dirname(__file__), "best_vitcnn_mobilenet.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=cfg.device))
        model.eval()
        return model
    return None

model = load_model()

# ==============================
# Image Transforms
# ==============================
val_transforms = transforms.Compose([
    transforms.Resize((cfg.img_size, cfg.img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ==============================
# Grad-CAM (MobileNetV3 last block)
# ==============================
def get_gradcam(image_tensor, original_image):
    model.eval()

    cnn_gradients = []
    cnn_activations = []

    def save_gradient(module, grad_input, grad_output):
        cnn_gradients.append(grad_output[0])

    def save_activation(module, inp, out):
        cnn_activations.append(out)

    # Hook into the last block of MobileNetV3
    target_layer = model.cnn.blocks[-1]
    hook_f = target_layer.register_forward_hook(save_activation)
    hook_b = target_layer.register_full_backward_hook(save_gradient)

    # Disable inplace ops so backward hooks work correctly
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
    output[0, pred_class].backward()

    # Restore inplace ops
    for m in inplace_layers:
        m.inplace = True

    hook_f.remove()
    hook_b.remove()

    # Compute CAM
    gradients = cnn_gradients[0].cpu().data.numpy()[0]   # (C, H, W)
    activations = cnn_activations[0].cpu().data.numpy()[0]  # (C, H, W)

    weights = np.mean(gradients, axis=(1, 2))
    cam = np.zeros(activations.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * activations[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (cfg.img_size, cfg.img_size))
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min())

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    orig_np = np.array(original_image.resize((cfg.img_size, cfg.img_size)))
    overlay = cv2.addWeighted(orig_np, 0.5, heatmap, 0.5, 0)

    return orig_np, heatmap, overlay, cfg.classes[pred_class], confidence, probs[0].detach().cpu().numpy()

# ==============================
# Streamlit UI
# ==============================
st.title("\U0001f9e0 FedViT-CNN: Brain Tumor Classification + Grad-CAM")
st.markdown(
    "Upload an **axial brain MRI scan**. The AI will classify the tumor type and generate a "
    "**Grad-CAM** heatmap highlighting the focal regions driving the prediction."
)

if model is None:
    st.error(
        "**Model weights not found.** "
        "Ensure `best_vitcnn_mobilenet.pth` is present in the repository root."
    )
else:
    uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_tensor = val_transforms(image).unsqueeze(0).to(cfg.device)

        with st.spinner("Analyzing MRI scan and generating Grad-CAM heatmap..."):
            orig_np, heatmap_np, overlay_np, pred_label, conf, probs = get_gradcam(img_tensor, image)

        st.write("---")

        # --- Metrics ---
        col1, col2, col3 = st.columns(3)
        with col1:
            label_display = "No Tumor" if pred_label == "notumor" else pred_label.capitalize()
            if pred_label == "notumor":
                st.success(f"No tumor detected ({conf:.1f}%)")
            else:
                st.error(f"Tumor detected: **{label_display}** ({conf:.1f}%)")
        with col2:
            st.metric("Predicted Diagnosis", label_display)
        with col3:
            st.metric("AI Confidence", f"{conf:.2f}%")

        st.write("---")

        # --- Images: 3 columns ---
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.subheader("Original MRI")
            st.image(orig_np, use_container_width=True)

        with col_b:
            st.subheader("Grad-CAM Heatmap")
            st.image(heatmap_np, use_container_width=True)
            st.caption("\U0001f534 Red regions = focal areas driving the AI prediction")

        with col_c:
            st.subheader("Overlay")
            st.image(overlay_np, use_container_width=True)
            st.caption("Heatmap blended onto original MRI")

        st.write("---")

        # --- Probability bar chart ---
        st.subheader("\U0001f4ca Classification Probabilities")
        import matplotlib.pyplot as plt
        class_labels = [c.capitalize() if c != "notumor" else "No Tumor" for c in cfg.classes]
        colors = ["#ef4444" if c == pred_label else "#60a5fa" for c in cfg.classes]
        fig, ax = plt.subplots(figsize=(8, 3), facecolor="#0e1117")
        ax.set_facecolor("#0e1117")
        bars = ax.barh(class_labels, probs * 100, color=colors)
        ax.set_xlabel("Probability (%)", color="white")
        ax.set_xlim(0, 100)
        ax.tick_params(colors="white")
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color="white")
        ax.set_title("Model Confidence per Class", color="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        plt.tight_layout()
        st.pyplot(fig)
