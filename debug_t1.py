
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
import sys

# Add src to path
try:
    from loader import get_loader
except ImportError:
    sys.path.append("src")
    from loader import get_loader

def debug_t1_peaks():
    # Check samples from both sets
    files_to_check = [
        Path(r"f:\learning\New folder\nmr\NMRMINE\data\T1\n1\100.csv"),
        Path(r"f:\learning\New folder\nmr\NMRMINE\data\Water\T1\100.csv"),
    ]
    
    print("--- Debug T1 Peaks ---")
    
    for file_path in files_to_check:
        if not file_path.exists():
            print(f"Skipping {file_path} (not found)")
            continue
            
        loader = get_loader(file_path)
        data = loader.load(file_path)
        
        # Max Scan
        max_idx = np.argmax(data.signal)
        max_val = data.signal[max_idx]
        
        # Shift
        time_shifted = data.time - data.time[max_idx]
        t_slice = time_shifted[time_shifted >= 0]
        s_slice = data.signal[time_shifted >= 0]
        
        # Find Peaks
        # "each t1 csv have 3 major peaks... the last one which is interesting"
        # We need to find all peaks first, then see if we can identify "3 major ones".
        # Let's use loose parameters first.
        peaks, props = find_peaks(
            s_slice,
            height=0.1 * max_val, # Assume major peaks are > 10%
            distance=200,
            prominence=0.05 * max_val
        )
        
        if 0 not in peaks:
            peaks = np.insert(peaks, 0, 0)
            
        print(f"\nFile: {file_path.name}")
        print(f"  Max Val: {max_val:.4f}")
        print(f"  Found {len(peaks)} peaks: {peaks}")
        
        for i, idx in enumerate(peaks):
            amp = s_slice[idx]
            print(f"    Peak {i}: Time={t_slice[idx]:.4f}, Amp={amp:.4f} ({amp/max_val*100:.1f}%)")
            
        if len(peaks) >= 3:
            print("  -> Has at least 3 peaks.")
            print(f"     Proposed Selection: Peak 0 (Time={t_slice[peaks[0]]:.4f}) and Peak -1 (Time={t_slice[peaks[-1]]:.4f})")
            sel_idx = [peaks[0], peaks[-1]]
            print(f"     Selected amps: {s_slice[sel_idx]}")
        else:
            print("  -> Less than 3 peaks found. Warning.")

if __name__ == "__main__":
    debug_t1_peaks()
