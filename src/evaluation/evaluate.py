import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    roc_auc_score, precision_score, recall_score, f1_score
)
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
from tqdm import tqdm

from src.data.dataset import ImageFileDataset 
from src.models.common_models import get_model

def run_evaluation(model_name, model_path, config, device):
    
    model_config = config['models'][model_name]
    train_config = config['training']
    paths_config = config['paths']

    # --- Data Handling ---
    image_size = model_config['image_size']
    data_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # --- Load Dataset ---
    print("Loading LIDC 2D dataset...")
    full_dataset = ImageFileDataset(data_dir=paths_config['processed_dir'], transform=None)

    # --- Split Dataset ---
    torch.manual_seed(train_config['seed'])
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    if val_size == 0:
        print("Error: Dataset is too small to create a validation split.")
        return
        
    _, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.transform = data_transform
    
    val_loader = DataLoader(val_dataset, batch_size=train_config['batch_size'], shuffle=False, num_workers=train_config['num_workers'])
    print(f"Evaluating on {len(val_dataset)} images.")

    # --- Load Model ---
    model = get_model(model_name, pretrained=False).to(device) # Set pretrained=False
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_scores = [] # For AUC

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            # Get probabilities for AUC
            scores = F.softmax(outputs, dim=1)[:, 1] # Get prob for class '1'
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    # --- Generate Metrics ---
    target_names = ['Benign (0)', 'Malignant (1)']
    
    print("\n--- Classification Report (Evaluation Metrics) ---")
    report = classification_report(all_labels, all_preds, target_names=target_names, zero_division=0)
    print(report)
    
    # --- Calculate All Metrics ---
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # Calculate AUC
    # Handle case where only one class is present in validation set
    try:
        auc = roc_auc_score(all_labels, all_scores)
    except ValueError:
        auc = 0.5 # Default to 0.5 if only one class predicted
        print("Warning: Only one class present in validation set. AUC set to 0.5.")

    # Calculate Specificity from Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = 0, 0, 0, 0
    
    if cm.shape == (1, 1):
        if all_labels[0] == 0: # Only negatives
            tn = cm[0, 0]
        else: # Only positives
            tp = cm[0, 0]
    elif cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()

    # Specificity = True Negatives / (True Negatives + False Positives)
    if (tn + fp) == 0:
        specificity = 0.0
    else:
        specificity = tn / (tn + fp)

    print(f"\n--- Summary Metrics ---")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f} (Sensitivity)")
    print(f"F1-Score:    {f1:.4f}")
    print(f"Specificity: {specificity:.4f} (True Negative Rate)")
    print(f"AUC:         {auc:.4f}")

    # --- Generate Confusion Matrix ---
    print("\nGenerating Confusion Matrix...")
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt='g', cmap='Blues')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    cm_save_path = os.path.join(paths_config['cm_dir'], f"{model_name}_confusion_matrix.png")
    plt.savefig(cm_save_path)
    print(f"Confusion Matrix saved to {cm_save_path}")

    # --- Save results to central JSON file ---
    json_path = paths_config['results_json']
    results_data = {}
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            try:
                results_data = json.load(f)
            except json.JSONDecodeError:
                results_data = {} # Overwrite corrupted file
            
    results_data[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Specificity": specificity,
        "AUC": auc
    }
    
    with open(json_path, 'w') as f:
        json.dump(results_data, f, indent=4)
    print(f"Results saved to {json_path}")