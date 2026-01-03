
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
import sys

# Add src to path
sys.path.append("src")
from loader import get_loader

def debug_n1():
    folder = Path(r"f:\learning\New folder\nmr\NMRMINE\data\3.2\T2\n1")
    csv_files = sorted(list(folder.glob("*.csv")))
    
    print(f"--- Debugging {folder.name} ---")
    
    for file_path in csv_files:
        loader = get_loader(file_path)
        data = loader.load(file_path)
        
        max_idx = np.argmax(data.signal)
        max_val = data.signal[max_idx]
        
        # Shift and slice
        time_shifted = data.time - data.time[max_idx]
        mask = time_shifted >= 0
        s_slice = data.signal[mask]
        t_slice = time_shifted[mask]
        
        # Debug with CURRENT params
        # height=0.15*max, distance=200, prominence=0.1*max
        peak_indices, properties = find_peaks(
            s_slice, 
            height=0.15 * max_val,
            distance=200,
            prominence=0.1 * max_val
        )
        
        if 0 not in peak_indices:
            peak_indices = np.insert(peak_indices, 0, 0)
        
        print(f"\nFile: {file_path.name}")
        print(f"  Max Val: {max_val:.4f}")
        print(f"  Found {len(peak_indices)} peaks:")
        
        for i, idx in enumerate(peak_indices):
            amp = s_slice[idx]
            print(f"    Peak {i}: Time={t_slice[idx]:.4f}, Amp={amp:.4f} ({amp/max_val*100:.1f}%)")

if __name__ == "__main__":
    debug_n1()
