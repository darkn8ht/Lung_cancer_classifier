# evaluate_all.ps1
# This script will evaluate all four models in sequence.

Write-Host "--- (1/4) Starting Evaluation for ResNet18 ---" -ForegroundColor Yellow
python main.py --mode eval --model resnet18

Write-Host "--- (2/4) Starting Evaluation for DenseNet121 ---" -ForegroundColor Yellow
python main.py --mode eval --model densenet121

Write-Host "--- (3/4) Starting Evaluation for EfficientNet-B0 ---" -ForegroundColor Yellow
python main.py --mode eval --model efficientnet_b0

Write-Host "--- (4/4) Starting Evaluation for Vision Transformer (ViT) ---" -ForegroundColor Yellow
python main.py --mode eval --model vit_tiny_patch16_224

Write-Host "--- All models evaluated successfully! ---" -ForegroundColor Cyan