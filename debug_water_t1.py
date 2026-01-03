
import numpy as np
from pathlib import Path
import sys
from scipy.signal import find_peaks

sys.path.append('src')
from loader import get_loader

def debug_water_t1():
    folder_path = Path(r"f:\learning\New folder\nmr\NMRMINE\data\Water\T1")
    # Check a few files
    files = sorted(list(folder_path.glob("*.csv")))[:5]
    
    print(f"Checking Water T1 files in {folder_path}")
    
    for f in files:
        try:
            loader = get_loader(f)
            data = loader.load(f)
            
            # DC Offset
            dc = np.median(data.signal)
            sig = data.signal - dc
            s_abs = np.abs(sig)
            max_val = np.max(s_abs)
            
            # User proposed relative threshold
            rel_thresh = 0.05 * max_val
            
            # My current fixed threshold
            fixed_thresh = 3.0
            
            # Check peaks with RELATIVE
            peaks_rel, _ = find_peaks(s_abs, height=rel_thresh, distance=200, prominence=rel_thresh/2)
            
            # Check peaks with EXACT current (3.0)
            peaks_curr, _ = find_peaks(s_abs, height=3.0, distance=200, prominence=3.0)
            
            print(f"\nFile: {f.name}")
            print(f"  Max Val: {max_val:.4f} V")
            print(f"  0.05*Max: {rel_thresh:.4f} V")
            print(f"  Fixed 3.0: 3.0000 V")
            
            print(f"  Peaks (Rel > {rel_thresh:.2f}): {len(peaks_rel)}")
            if len(peaks_rel) > 0:
                 last = peaks_rel[-1]
                 print(f"    Last Peak Amp: {s_abs[last]:.4f}")
            
            print(f"  Peaks (Fixed > 3.0): {len(peaks_curr)}")
            if len(peaks_curr) > 0:
                 last = peaks_curr[-1]
                 print(f"    Last Peak Amp: {s_abs[last]:.4f}")

        except Exception as e:
            print(f"Error reading {f.name}: {e}")

if __name__ == "__main__":
    debug_water_t1()
