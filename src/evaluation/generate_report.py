import json
import os
import pandas as pd
import yaml

def run_report():
    """
    Loads the comparison_results.json file and prints a 
    Markdown table comparing all evaluated models.
    """
    
    # Load config to get the path
    try:
        with open('config.yml', 'r') as f:
            config = yaml.safe_load(f)
        json_path = config['paths']['results_json']
    except FileNotFoundError:
        print("FATAL: config.yml not found.")
        return
    except KeyError:
        print("FATAL: Could not find 'results_json' in config.yml.")
        return
        
    # Load the results data
    if not os.path.exists(json_path):
        print(f"Error: Results file not found at {json_path}")
        print("Please run 'python main.py --mode eval --model [model_name]' at least once.")
        return

    try:
        with open(json_path, 'r') as f:
            results_data = json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Results file {json_path} is corrupted. Please delete it and re-run evaluations.")
        return
        
    if not results_data:
        print("Error: Results file is empty. Please run evaluations.")
        return

    # Convert the dictionary to a pandas DataFrame for easy formatting
    # We use .T (transpose) to make models the rows
    df = pd.DataFrame.from_dict(results_data).T 
    
    # Round all values to 4 decimal places for a clean table
    df = df.round(4)
    
    # Re-order columns to a more logical layout
    columns_order = ["Accuracy", "AUC", "Recall", "Specificity", "Precision", "F1-Score"]
    # Filter for columns that actually exist, in case one failed
    df = df[[col for col in columns_order if col in df.columns]]
    
    print("\n--- 📊 Model Performance Comparison ---")
    
    # Print the DataFrame as a Markdown table
    print(df.to_markdown())
    print("\n")