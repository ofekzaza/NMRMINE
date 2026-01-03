
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
import sys

# Add src to path
sys.path.append("src")
from loader import get_loader

def debug_450_loose(file_path):
    loader = get_loader(file_path)
    data = loader.load(file_path)
    
    max_idx = np.argmax(data.signal)
    max_val = data.signal[max_idx]
    
    # Shift and slice
    time_shifted = data.time - data.time[max_idx]
    mask = time_shifted >= 0
    s_slice = data.signal[mask]
    t_slice = time_shifted[mask]
    
    print(f"--- Debug Looser Params for {file_path.name} ---")
    print(f"Max Value: {max_val}")
    
    # Test 1: Just lower height
    peaks_1, _ = find_peaks(s_slice, height=0.05 * max_val)
    print(f"Test 1 (Height=0.05*Max): found {len(peaks_1)} peaks")
    for idx in peaks_1:
         print(f"  Idx={idx}, Time={t_slice[idx]:.4f}, Amp={s_slice[idx]:.4f}")

    # Test 2: Height=0.1*Max
    peaks_2, _ = find_peaks(s_slice, height=0.1 * max_val)
    print(f"Test 2 (Height=0.1*Max): found {len(peaks_2)} peaks")
    
    # Test 3: Current settings but lower height
    peaks_3, _ = find_peaks(s_slice, height=0.1 * max_val, distance=200) # Removed prominence for now
    print(f"Test 3 (Height=0.1, Dist=200): found {len(peaks_3)} peaks")
    for idx in peaks_3:
        print(f"  Idx={idx}, Time={t_slice[idx]:.4f}, Amp={s_slice[idx]:.4f}")

if __name__ == "__main__":
    p1 = Path(r"f:\learning\New folder\nmr\NMRMINE\data\T2\450.csv")
    if p1.exists():
        debug_450_loose(p1)
