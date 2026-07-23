# ==============================
# 🧠 FedViT-CNN (MobileNetV3-Small + ViT-Tiny)
# Brain Tumor Classification
# ==============================

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import timm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import gc
import cv2


# ==============================
# Configuration
# ==============================
class Config:
    # Local dataset path
    dataset_path = r"c:\OTHERS\projects\CAPSTONE\brain-tumor-mri-dataset"
    classes = ['glioma', 'meningioma', 'pituitary', 'notumor']
    img_size = 224
    batch_size = 16  # Reduced for 4GB VRAM
    epochs = 15
    lr = 1e-4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()
print(f"✅ Using device: {cfg.device}")
if cfg.device == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")


# ==============================
# Dataset
# ==============================
def list_images_from_folders(root, classes):
    pairs = []
    for idx, cls in enumerate(classes):
        folder = os.path.join(root, cls)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    pairs.append((os.path.join(folder, f), idx))
    return pairs


class BrainTumorDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path, lbl = self.pairs[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, lbl


train_transforms = transforms.Compose([
    transforms.Resize((cfg.img_size, cfg.img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

val_transforms = transforms.Compose([
    transforms.Resize((cfg.img_size, cfg.img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

train_root = os.path.join(cfg.dataset_path, "Training")
test_root = os.path.join(cfg.dataset_path, "Testing")

train_pairs = list_images_from_folders(train_root, cfg.classes)
test_pairs = list_images_from_folders(test_root, cfg.classes)

print(f"🧩 Train images: {len(train_pairs)} | Test images: {len(test_pairs)}")


# ==============================
# DataLoaders
# ==============================
train_loader = DataLoader(
    BrainTumorDataset(train_pairs, transform=train_transforms),
    batch_size=cfg.batch_size,
    shuffle=True,
    num_workers=0  # Use 0 on Windows to avoid multiprocessing issues
)

val_loader = DataLoader(
    BrainTumorDataset(test_pairs, transform=val_transforms),
    batch_size=cfg.batch_size,
    shuffle=False,
    num_workers=0
)

print("✅ DataLoaders ready:",
      f"\nTrain batches: {len(train_loader)}",
      f"\nVal batches: {len(val_loader)}")


# ==============================
# Model: MobileNetV3-Small + ViT-Tiny Fusion
# ==============================
class FedViTCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # ✅ Use MobileNetV3-Small instead of ResNet34 (lighter, mobile-optimized)
        self.cnn = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=0)
        self.cnn_fc = nn.Linear(1024, 256)  # MobileNetV3-Small outputs 1024-dim features when num_classes=0

        # ✅ Use smaller Vision Transformer (ViT tiny)
        self.vit = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=0)
        self.vit_fc = nn.Linear(192, 256)

        # ✅ Fusion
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
        
        # Apply attention weighting
        attn_weights = self.attention_fusion(combined)
        attended_features = combined * attn_weights
        
        return self.classifier(attended_features)


if __name__ == '__main__':
    
    torch.cuda.empty_cache()
    gc.collect()
    
    model = FedViTCNN(num_classes=len(cfg.classes)).to(cfg.device)
    print("✅ FedViT-CNN (MobileNetV3 + ViT-Tiny) model loaded on", cfg.device)
    
    # Print model param count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    
    # ==============================
    # Training Functions
    # ==============================
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    
    from torch.amp import autocast, GradScaler
    scaler = GradScaler('cuda')
    
    
    def train_one_epoch(model, loader, optimizer, criterion):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in tqdm(loader, desc="Training", leave=False):
            imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
            optimizer.zero_grad()
    
            with autocast('cuda'):  # ✅ Mixed precision
                outputs = model(imgs)
                loss = criterion(outputs, labels)
    
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return total_loss / len(loader), correct / total
    
    
    def validate(model, loader, criterion):
        model.eval()
        total_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(loader, desc="Validation", leave=False):
                imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return total_loss / len(loader), correct / total
    
    
    # ==============================
    # Training Loop
    # ==============================
    print("\n" + "="*50)
    print("🚀 Starting Training...")
    print("="*50)
    
    best_acc = 0
    save_path = os.path.join(cfg.dataset_path, "..", "best_fedvitcnn_mobilenet.pth")
    
    for epoch in range(cfg.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = validate(model, val_loader, criterion)
    
        print(f"Epoch [{epoch+1}/{cfg.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
    
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  💾 New best model saved! (Val Acc: {best_acc*100:.2f}%)")
    
    print(f"\n✅ Training done! Best Val Accuracy: {best_acc*100:.2f}%")
    
    
    # ==============================
    # Evaluation
    # ==============================
    print("\n" + "="*50)
    print("📊 Evaluating on Test Set...")
    print("="*50)
    
    test_loader = DataLoader(
        BrainTumorDataset(test_pairs, transform=val_transforms),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Load best model
    model.load_state_dict(torch.load(save_path, map_location=cfg.device))
    model.eval()
    
    correct, total = 0, 0
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing"):
            imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
    
    test_acc = 100 * correct / total
    print(f"\n✅ Test Accuracy: {test_acc:.2f}%\n")
    
    # Classification Report
    print("📋 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=cfg.classes))
    
    # Confusion Matrix
    try:
        import seaborn as sns
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=cfg.classes, yticklabels=cfg.classes)
        plt.title("Confusion Matrix (MobileNetV3 + ViT)")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.dataset_path, "..", "confusion_matrix_mobilenet.png"), dpi=150)
        print("📊 Confusion matrix saved to confusion_matrix_mobilenet.png")
    
        # Per-class accuracy bar chart
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        plt.figure(figsize=(6, 4))
        sns.barplot(x=cfg.classes, y=per_class_acc)
        plt.ylim(0, 1)
        plt.ylabel("Accuracy")
        plt.title("Per-Class Accuracy (MobileNetV3 + ViT)")
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.dataset_path, "..", "per_class_accuracy_mobilenet.png"), dpi=150)
        print("📊 Per-class accuracy chart saved to per_class_accuracy_mobilenet.png")
    except ImportError:
        print("⚠️ seaborn not installed, skipping plots")
    
    # ==============================
    # Clinical XAI Heatmaps (Grad-CAM & ViT Feature Map)
    # ==============================
    def generate_xai_heatmaps(model, image_tensor, original_image, save_path):
        print("\n" + "="*50)
        print("🧠 Generating XAI Heatmaps...")
        print("="*50)
        
        model.eval()
        
        # --- 1. CNN Grad-CAM ---
        # Attach hooks to the final convolutional layer of MobileNetV3
        cnn_gradients = []
        cnn_activations = []
        
        def save_gradient(module, grad_input, grad_output):
            cnn_gradients.append(grad_output[0])
            
        def save_activation(module, inp, out):
            cnn_activations.append(out)
            
        target_layer = model.cnn.blocks[-1]
        hook_f = target_layer.register_forward_hook(save_activation)
        hook_b = target_layer.register_full_backward_hook(save_gradient)
        
        # Temporarily disable inplace operations to avoid PyTorch BackwardHook errors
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
        
        # Backward pass for CNN Grad-CAM
        model.zero_grad()
        class_loss = output[0, pred_class]
        class_loss.backward()
        
        # Restore inplace operations
        for m in inplace_layers:
            m.inplace = True
            
        # Remove hooks
        hook_f.remove()
        hook_b.remove()
        
        # --- Compute CNN Grad-CAM ---
        gradients = cnn_gradients[0].cpu().data.numpy()[0]
        activations = cnn_activations[0].cpu().data.numpy()[0]
        
        # Global Average Pooling on gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weight activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0) # ReLU
        cam = cv2.resize(cam, (cfg.img_size, cfg.img_size))
        if np.max(cam) > 0:
            cam = cam - np.min(cam)
            cam = cam / np.max(cam)
            
        heatmap_cnn = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap_cnn = cv2.cvtColor(heatmap_cnn, cv2.COLOR_BGR2RGB)
        
        # Original image for overlay
        orig_img_np = np.array(original_image.resize((cfg.img_size, cfg.img_size)))
        
        # Overlay CNN
        alpha = 0.5
        overlay_cnn = cv2.addWeighted(orig_img_np, alpha, heatmap_cnn, 1 - alpha, 0)
        
        # --- Plotting ---
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(orig_img_np)
        axes[0].set_title(f"Original MRI (Pred: {cfg.classes[pred_class]} | {confidence:.1f}%)")
        axes[0].axis("off")
        
        axes[1].imshow(overlay_cnn)
        axes[1].set_title("CNN Grad-CAM")
        axes[1].axis("off")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"✅ XAI clinical heatmaps saved to {save_path}")
    
    # --- Trigger XAI Generation ---
    # Grab a single batch from the test loader
    test_iter = iter(test_loader)
    imgs, labels = next(test_iter)
    img_tensor = imgs[0:1].to(cfg.device) # First image as tensor [1, 3, 224, 224]
    
    # To get the original image, we need to bypass normalization. 
    # We'll just load the first path from the dataset for visualization.
    first_path, first_lbl = test_loader.dataset.pairs[0]
    original_img = Image.open(first_path).convert("RGB")
    
    xai_save_path = os.path.join(cfg.dataset_path, "..", "xai_clinical_heatmaps.png")
    generate_xai_heatmaps(model, img_tensor, original_img, xai_save_path)
    
    print("\n✅ All done!")
