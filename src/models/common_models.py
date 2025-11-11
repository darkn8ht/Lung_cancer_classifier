import torch.nn as nn
from torchvision import models
import timm

def get_model(model_name, num_classes=2, pretrained=True):
    """
    Loads a pretrained model and adapts it for our 2-class (Benign/Malignant) task.
    """
    model = None
    
    if model_name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
    elif model_name == 'densenet121':
        model = models.densenet121(pretrained=pretrained)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        
    elif model_name == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=pretrained)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        
    elif model_name == 'vit_tiny_patch16_224':
        model = timm.create_model('vit_tiny_patch16_224', pretrained=pretrained)
        model.head = nn.Linear(model.head.in_features, num_classes)

    else:
        raise ValueError(f"Model '{model_name}' not supported.")
        
    return model