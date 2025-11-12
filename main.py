import argparse
import yaml
import os
import torch

# Import functions from our 'src' package
from src.training.train_classifier import run_training
from src.evaluation.evaluate import run_evaluation
from src.evaluation.visualize import run_visualization
from src.evaluation.generate_report import run_report # <-- ADD THIS IMPORT

def main():
    parser = argparse.ArgumentParser(description="Lung Cancer Capstone Project Main Runner")
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'eval', 'vis', 'report'],
                        help="Mode to run: 'train', 'eval', 'vis', or 'report'") # <-- 'report' IS NOW A CHOICE
    
    parser.add_argument('--model', type=str, 
                        choices=['resnet18', 'densenet121', 'efficientnet_b0', 'vit_tiny_patch16_224'],
                        help="Model architecture (required for train, eval, vis)")
    
    parser.add_argument('--config', type=str, default='config.yml',
                        help="Path to the configuration file.")
    
    parser.add_argument('--image_path', type=str, 
                        help="Path to a single image for visualization (required for 'vis' mode).")

    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # --- Mode-specific logic ---
    
    if args.mode == 'report':
        run_report()
        return # We are done, exit here

    # All other modes require a model
    if not args.model:
        print("Error: --model argument is required for 'train', 'eval', or 'vis' mode.")
        return

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Ensure directories exist
    os.makedirs(config['paths']['save_dir'], exist_ok=True)
    os.makedirs(config['paths']['cm_dir'], exist_ok=True)
    os.makedirs(config['paths']['gradcam_dir'], exist_ok=True)

    # --- Execute requested mode ---
    
    if args.mode == 'train':
        print(f"--- Starting Training for {args.model} ---")
        run_training(
            model_name=args.model,
            config=config,
            device=device
        )
        print("--- Training Complete ---")

    elif args.mode == 'eval':
        print(f"--- Starting Evaluation for {args.model} ---")
        model_path = os.path.join(config['paths']['save_dir'], f"{args.model}_best.pth")
        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}. Please train the model first.")
            return
            
        run_evaluation(
            model_name=args.model,
            model_path=model_path,
            config=config,
            device=device
        )
        print("--- Evaluation Complete ---")

    elif args.mode == 'vis':
        print(f"--- Starting Visualization for {args.model} ---")
        if not args.image_path:
            print("Error: --image_path is required for visualization mode.")
            return
            
        model_path = os.path.join(config['paths']['save_dir'], f"{args.model}_best.pth")
        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}. Please train the model first.")
            return

        run_visualization(
            model_name=args.model,
            model_path=model_path,
            image_path=args.image_path,
            config=config,
            device=device
        )
        print("--- Visualization Complete ---")

if __name__ == "__main__":
    main()