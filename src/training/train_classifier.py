import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
import os

from src.data.dataset import ImageFileDataset 
from src.models.common_models import get_model

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Training"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    
    return epoch_loss, epoch_acc, precision, recall, f1

def run_training(model_name, config, device):
    
    model_config = config['models'][model_name]
    train_config = config['training']
    
    # --- Data Handling ---
    image_size = model_config['image_size']
    
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
    }
    
    # --- Create the dataset ---
    print("Loading LIDC 2D dataset...")
    full_dataset = ImageFileDataset(data_dir=config['paths']['processed_dir'], transform=None)
    
    if len(full_dataset) == 0:
        print("Error: No data found in 'data/processed/LIDC/'.")
        print("Did you run 'python src/data/preprocess.py' first?")
        return

    # --- Split the dataset ---
    torch.manual_seed(train_config['seed'])
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    if train_size == 0 or val_size == 0:
        print(f"Error: Dataset is too small ({len(full_dataset)} images) to create a train/val split.")
        return
        
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Set the correct transforms for the train/val subsets
    train_dataset.dataset.transform = data_transforms['train']
    val_dataset.dataset.transform = data_transforms['val']
    
    train_loader = DataLoader(train_dataset, batch_size=train_config['batch_size'], shuffle=True, num_workers=train_config['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=train_config['batch_size'], shuffle=False, num_workers=train_config['num_workers'])
    
    print(f"\nTotal training images: {len(train_dataset)}")
    print(f"Total validation images: {len(val_dataset)}")
    
    # --- Model, Loss, Optimizer ---
    model = get_model(model_name, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=train_config['learning_rate'])
    
    # --- Training Loop w/ Early Stopping ---
    best_val_acc = 0.0
    best_val_loss = float('inf') # We want to minimize loss
    epochs_no_improve = 0
    
    # Get patience from config, default to 5 if not specified
    patience = train_config.get('patience', 5) 
    
    for epoch in range(train_config['epochs']):
        print(f"\n--- Epoch {epoch+1}/{train_config['epochs']} ---")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        val_loss, val_acc, precision, recall, f1 = validate_epoch(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")
        
        # --- Early Stopping & Model Saving Logic ---
        
        # We save the model if validation ACCURACY improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(config['paths']['save_dir'], f"{model_name}_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"New best accuracy model saved to {save_path}")
        
        # We check for early stopping if validation LOSS does not improve
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"Epochs with no loss improvement: {epochs_no_improve}/{patience}")

        # Trigger early stopping
        if epochs_no_improve >= patience:
            print(f"\n--- Early stopping triggered after {patience} epochs with no improvement on validation loss. ---")
            break