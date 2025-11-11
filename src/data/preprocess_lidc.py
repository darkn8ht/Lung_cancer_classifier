import pylidc as pl
import numpy as np
import os
from skimage.transform import resize
from tqdm import tqdm
import warnings
import yaml

# --- NO MORE MANUAL PATH SETTING ---
# We will trust the pylidc.conf file, which is working.


# --- Configuration ---
# Load config to get paths and settings
try:
    with open('config.yml', 'r') as f:
        config = yaml.safe_load(f)
        
    pre_config = config['preprocessing']
    OUTPUT_DIR = config['paths']['lidc_dir']
    
    # We will use this number to build the patient ID list
    N_SCANS_TO_PROCESS = pre_config['n_scans_to_process'] 
    
    PATCH_SIZE = pre_config['patch_size']
    HU_WINDOW_MIN = pre_config['hu_min']
    HU_WINDOW_MAX = pre_config['hu_max']
    
except FileNotFoundError:
    print("FATAL: config.yml not found. Please run this script from the project root.")
    exit()

# --- Helper Functions ---

def normalize_hu(image):
    """Normalize Hounsfield Units to [0, 1] range for lung window."""
    image = (image - HU_WINDOW_MIN) / (HU_WINDOW_MAX - HU_WINDOW_MIN)
    image[image > 1] = 1.
    image[image < 0] = 0.
    return image

def get_consensus_label(nodule):
    """
    Get a consensus label (Benign/Malignant) for a nodule.
    """
    malignancies = [ann.malignancy for ann in nodule] # Get all scores
    if not malignancies:
        return None
    
    mean_malignancy = np.mean(malignancies)
    
    # If the average score is over 3, we call it malignant.
    # We will group anything 3 or less (including indeterminate) as 'benign'.
    if mean_malignancy > 3:
        return 'malignant'
    else:
        return 'benign'

def process_scans():
    """
    Main preprocessing function.
    Iterates specific scans, extracts nodules, normalizes, resizes, and saves them.
    """
    benign_dir = os.path.join(OUTPUT_DIR, 'benign')
    malignant_dir = os.path.join(OUTPUT_DIR, 'malignant')
    os.makedirs(benign_dir, exist_ok=True)
    os.makedirs(malignant_dir, exist_ok=True)
    
    print("Querying scans... This will read from your local 'data/raw_lidc/' folder.")
    
    # --- THIS IS THE CRITICAL CHANGE ---
    # We remove the .filter() and .limit().
    # pylidc will now scan the directory defined in your pylidc.conf,
    # find all .xml files, find all patient folders, and build its index.
    scans = pl.query(pl.Scan)
    # --- END OF CHANGE ---

    scan_count = scans.count()
    print(f"Found {scan_count} scans in your data directory.")
    
    benign_count = 0
    malignant_count = 0
    warnings.filterwarnings('ignore')

    if scan_count == 0:
        print("\nError: No scans found.")
        print("Please double-check your 'pylidc.conf' file and data directory.")
        return

    # We will still only process the 15 you care about
    processed_count = 0
    patient_ids_to_process = [f"LIDC-IDRI-{i:04d}" for i in range(1, N_SCANS_TO_PROCESS + 1)]

    for scan in tqdm(scans, desc="Processing Scans", total=scan_count):
        # Only process the first 15 patients
        if scan.patient_id not in patient_ids_to_process:
            continue
        
        processed_count += 1
        try:
            # Load the volume directly from the path
            scan_vol = scan.to_volume(verbose=False)
            
        except Exception as e:
            print(f"\nError loading scan {scan.patient_id}: {e}")
            continue

        # This function will now work because the query has built the index
        nodules = scan.cluster_annotations(verbose=False) 
        
        for i, nodule in enumerate(nodules):
            label = get_consensus_label(nodule)
            if label is None:
                continue
                
            try:
                # 'pad' adds padding around the nodule's bounding box
                nodule_vol = nodule.volume_in_scan(pad=np.array([[20,20], [20,20], [5,5]]), 
                                                    scan_vol=scan_vol)
            except Exception as e:
                # This can fail if nodule is too close to scan edge
                continue

            # 1. Normalize
            normalized_vol = normalize_hu(nodule_vol)
            
            # 2. Resize to uniform shape
            resized_vol = resize(normalized_vol, 
                                 (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE), 
                                 order=1, 
                                 mode='constant', 
                                 cval=0)
            
            # 3. Save the patch
            if label == 'benign':
                save_path = os.path.join(benign_dir, f"{scan.patient_id}_{i}.npy")
                benign_count += 1
            else:
                save_path = os.path.join(malignant_dir, f"{scan.patient_id}_{i}.npy")
                malignant_count += 1
                
            np.save(save_path, resized_vol.astype(np.float32))
            
    print("\n--- LIDC Subset Preprocessing Complete ---")
    print(f"Scanned {scan_count} total patients in directory.")
    print(f"Processed {processed_count} scans (patients 1-15).")
    print(f"Saved {benign_count} benign patches.")
    print(f"Saved {malignant_count} malignant patches.")

if __name__ == '__main__':
    process_scans()