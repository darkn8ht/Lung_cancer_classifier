import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os
from tqdm import tqdm

# Simplified imports:
from src.data.dataset import LidcPatchDataset
from src.models.common_models import get_model

def run_evaluation(model_name, model_path, config, device):
    
    model_config = config['models'][model_name]
    train_config = config['training']

    # --- Data Handling ---
    image_size = model_config['image_size']

    # We only need validation transforms
    data_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # --- Load Dataset ---
    print("Loading LIDC dataset...")
    full_dataset = LidcPatchDataset(data_dir=config['paths']['lidc_dir'], transform=None)

    # --- Split Dataset ---
    # We MUST use the same seed as training to get the *correct* validation set
    torch.manual_seed(train_config['seed'])
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    if val_size == 0:
        print("Error: Dataset is too small to create a validation split.")
        return
        
    _, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Set the transform for the validation set
    val_dataset.dataset.transform = data_transform
    
    val_loader = DataLoader(val_dataset, batch_size=train_config['batch_size'], shuffle=False, num_workers=train_config['num_workers'])
    print(f"Evaluating on {len(val_dataset)} images.")

    # --- Load Model ---
    model = get_model(model_name, pretrained=False).to(device) # Set pretrained=False
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- Generate Reports (Your "Evaluation Matrices") ---
    target_names = ['Benign (0)', 'Malignant (1)']
    
    print("\n--- Classification Report (Evaluation Matrices) ---")
    report = classification_report(all_labels, all_preds, target_names=target_names, zero_division=0)
    print(report)
    
    print(f"Overall Accuracy: {accuracy_score(all_labels, all_preds):.4f}")

    # --- Generate Confusion Matrix ---
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    
    # Ensure CM has shape (2, 2) even if model only predicted one class
    if cm.shape == (1, 1):
        # Model only predicted one class (e.g., all 0)
        if all_labels[0] == 0:
            cm = np.array([[cm[0][0], 0], [0, 0]]) # All were class 0
        else:
            cm = np.array([[0, 0], [0, cm[0][0]]]) # All were class 1

    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt='g', cmap='Blues')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    cm_save_path = os.path.join(config['paths']['cm_dir'], f"{model_name}_confusion_matrix.png")
    plt.savefig(cm_save_path)
    print(f"Confusion Matrix saved to {cm_save_path}")