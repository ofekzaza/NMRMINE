
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from scipy.signal import find_peaks

# Add src to path to import loader
sys.path.append('src')
from loader import get_loader

def debug_t1_root():
    folder_path = Path(r"f:\learning\New folder\nmr\NMRMINE\data\T1")
    # files_to_check = ["50.csv", "100.csv", "150.csv", "200.csv", "250.csv"]
    # Check all CSVs
    files = sorted(list(folder_path.glob("*.csv")))
    
    print(f"Checking {len(files)} files in {folder_path}")
    
    for f in files:
        try:
            loader = get_loader(f)
            data = loader.load(f)
            
            # 1. Removing DC Offset (Current Logic)
            dc = np.median(data.signal)
            sig = data.signal - dc
            current_abs = np.abs(sig)
            max_val = np.max(current_abs)
            
            # Current Params
            peaks_curr, _ = find_peaks(current_abs, height=0.1*max_val, distance=200, prominence=0.05*max_val)
            
            # User Proposed: Height > 2
            peaks_strict, _ = find_peaks(current_abs, height=2.0, distance=200, prominence=1.0) # increased prom too
            
            print(f"\nFile: {f.name}")
            print(f"  Max Val (Abs): {max_val:.4f}")
            print(f"  Current Peaks: {len(peaks_curr)} -> Amps: {current_abs[peaks_curr]}")
            print(f"  Strict  Peaks: {len(peaks_strict)} -> Amps: {current_abs[peaks_strict]}")
            
            if len(peaks_strict) > 0:
                 last_strict = peaks_strict[-1]
                 print(f"  Strict Last Peak Amp: {current_abs[last_strict]:.4f}")
            
        except Exception as e:
            print(f"Error reading {f.name}: {e}")

if __name__ == "__main__":
    debug_t1_root()
