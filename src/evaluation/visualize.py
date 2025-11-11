import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from PIL import Image

from src.models.common_models import get_model

class GradCAM:
    """
    Helper class to implement Grad-CAM.
    This hooks into the model to get gradients and activations.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.save_activation)
        # Use register_full_backward_hook for modern PyTorch
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def __call__(self, x):
        self.model.eval()
        output = self.model(x)
        
        pred_class_idx = output.argmax(dim=1).item()
        score = output[:, pred_class_idx]

        self.model.zero_grad()
        score.backward()

        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        cam = np.maximum(cam, 0) # Apply ReLU
        cam = cv2.resize(cam, (x.shape[2], x.shape[3]))
        cam -= np.min(cam)
        cam /= np.max(cam)
        return cam, pred_class_idx

def show_cam_on_image(img, cam, pred_class_name):
    """Superimpose the CAM heatmap on the original image"""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    
    img = img / np.max(img) # Normalize image
    if len(img.shape) == 2: # if grayscale
        img = np.stack([img, img, img], axis=-1)
        
    superimposed_img = heatmap * 0.4 + np.float32(img)
    superimposed_img = superimposed_img / np.max(superimposed_img)
    
    plt.imshow(superimposed_img)
    plt.title(f"Prediction: {pred_class_name}")
    plt.axis('off')

def get_target_layer(model, model_name, target_layer_str):
    """Dynamically get the target layer from the model using the string from config."""
    layers = target_layer_str.split('.')
    m = model
    for layer in layers:
        if '[' in layer: # handles indexing like 'layer4[-1]'
            base_layer = layer.split('[')[0]
            index = int(layer.split('[')[1].replace(']', ''))
            m = getattr(m, base_layer)[index]
        else:
            m = getattr(m, layer)
    return m

def run_visualization(model_name, model_path, image_path, config, device):
    
    model_config = config['models'][model_name]

    # --- Load Model ---
    model = get_model(model_name, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # --- Set up Grad-CAM ---
    try:
        target_layer_str = model_config['gradcam_target']
        target_layer = get_target_layer(model, model_name, target_layer_str)
        grad_cam = GradCAM(model, target_layer)
    except Exception as e:
        print(f"Error setting up Grad-CAM target layer '{model_config.get('gradcam_target', 'N/A')}': {e}")
        print("Please check the layer name in config.yml")
        return

    # --- Load and Transform Image ---
    image_size = model_config['image_size']
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    original_pil_img = Image.open(image_path).convert("RGB")
    original_pil_img = original_pil_img.resize((image_size, image_size))
    tensor_img = transform(original_pil_img).unsqueeze(0).to(device)
    
    # --- Generate CAM ---
    cam, pred_class_idx = grad_cam(tensor_img)
    
    original_np_img = np.array(original_pil_img) / 255.0
    
    target_names = ['Benign', 'Malignant']
    pred_class_name = target_names[pred_class_idx]
    
    print(f"Image: {image_path}")
    print(f"Predicted Class: {pred_class_name}")

    # --- Show and Save Image ---
    plt.figure(figsize=(8, 8))
    show_cam_on_image(original_np_img, cam, pred_class_name)
    
    save_path = os.path.join(config['paths']['gradcam_dir'], f"{model_name}_gradcam_{os.path.basename(image_path)}")
    plt.savefig(save_path)
    print(f"Grad-CAM visualization saved to {save_path}")