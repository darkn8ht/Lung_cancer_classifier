import os
import shutil
import yaml
from tqdm import tqdm
import warnings

def process_data():
    """
    Walks the raw data directory, parses malignancy from the *parent folder name*
    (nodule-0, nodule-1, nodule-2), and copies images from the 'images' subfolder
    to the 'benign' or 'malignant' folders.
    """
    
    # Load configuration
    try:
        with open('config.yml', 'r') as f:
            config = yaml.safe_load(f)
        # This path must match your config.yml:
        RAW_DIR = config['paths']['raw_lidc_dir'] 
        PROCESSED_DIR = config['paths']['processed_dir']
    except FileNotFoundError:
        print("FATAL: config.yml not found. Please run this script from the project root.")
        return
    except KeyError:
        print("FATAL: Could not find 'raw_lidc_dir' or 'processed_dir' in config.yml.")
        print("Please ensure your config.yml file is correct.")
        return

    # Define output directories
    benign_dir = os.path.join(PROCESSED_DIR, 'benign')
    malignant_dir = os.path.join(PROCESSED_DIR, 'malignant')
    os.makedirs(benign_dir, exist_ok=True)
    os.makedirs(malignant_dir, exist_ok=True)

    benign_count = 0
    malignant_count = 0
    
    # Suppress warnings if any images are invalid
    warnings.filterwarnings('ignore', category=UserWarning, module='PIL')

    print(f"Walking directory: {RAW_DIR}...")
    
    # os.walk will go through every subfolder
    for root, dirs, files in tqdm(os.walk(RAW_DIR), desc="Scanning folders"):
        
        # We only care about the folders named 'images'
        # root will be .../LIDC-IDRI-0001/nodule-0/images
        if os.path.basename(root) == 'images':
            
            # Get the parent folder's name (e.g., 'nodule-0', 'nodule-1', 'nodule-2')
            parent_dir = os.path.dirname(root)
            nodule_folder_name = os.path.basename(parent_dir)
            
            # Get the patient folder name (e.g., 'LIDC-IDRI-0001')
            patient_dir = os.path.dirname(parent_dir)
            patient_folder_name = os.path.basename(patient_dir)

            # Assign the label based on the folder name
            if nodule_folder_name == 'nodule-2':
                # This is Malignancy 4 or 5
                label = 'malignant'
            elif nodule_folder_name in ['nodule-0', 'nodule-1']:
                # nodule-0 is Malignancy 1 or 2
                # nodule-1 is Malignancy 3 (Indeterminate)
                # We will group them all as 'benign'
                label = 'benign'
            else:
                # This isn't a folder we care about (e.g., could be a mask folder)
                continue
                
            # Now copy all image files from this 'images' folder
            for filename in files:
                if filename.endswith('.png'):
                    source_path = os.path.join(root, filename)
                    
                    # Create a unique name to avoid collisions
                    # e.g., "LIDC-IDRI-0001_nodule-0_slice-0.png"
                    new_filename = f"{patient_folder_name}_{nodule_folder_name}_{filename}"
                    
                    if label == 'malignant':
                        dest_path = os.path.join(malignant_dir, new_filename)
                        malignant_count += 1
                    else:
                        dest_path = os.path.join(benign_dir, new_filename)
                        benign_count += 1
                    
                    shutil.copy(source_path, dest_path)

    print("\n--- Preprocessing Complete ---")
    print(f"Saved {benign_count} benign image slices.")
    print(f"Saved {malignant_count} malignant image slices.")

if __name__ == '__main__':
    process_data()