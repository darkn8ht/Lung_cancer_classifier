# train_all.ps1
# This script will train all four models in sequence.

Write-Host "--- (1/4) Starting Training for ResNet18 ---" -ForegroundColor Green
python main.py --mode train --model resnet18

Write-Host "--- (2/4) Starting Training for DenseNet121 ---" -ForegroundColor Green
python main.py --mode train --model densenet121

Write-Host "--- (3/4) Starting Training for EfficientNet-B0 ---" -ForegroundColor Green
python main.py --mode train --model efficientnet_b0

Write-Host "--- (4/4) Starting Training for Vision Transformer (ViT) ---" -ForegroundColor Green
python main.py --mode train --model vit_tiny_patch16_224

Write-Host "--- All models trained successfully! ---" -ForegroundColor Cyan