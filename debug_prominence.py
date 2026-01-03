
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from scipy.signal import find_peaks

sys.path.append('src')
from loader import get_loader

def debug_prominence():
    folder_path = Path(r"f:\learning\New folder\nmr\NMRMINE\data\T1")
    files = ["50.csv", "100.csv", "150.csv", "200.csv"]
    
    print(f"Checking Prominences in {folder_path}")
    
    for fname in files:
        f = folder_path / fname
        if not f.exists(): continue
        
        try:
            loader = get_loader(f)
            data = loader.load(f)
            
            # DC Offset
            dc = np.median(data.signal)
            sig = data.signal - dc
            s_abs = np.abs(sig)
            
            # Find peaks with minimal filter to see everything
            peaks, props = find_peaks(s_abs, height=2.0, prominence=0.1)
            
            print(f"\nFile: {fname}")
            print(f"  Peaks detected: {len(peaks)}")
            for i, p in enumerate(peaks):
                h = props['peak_heights'][i]
                prom = props['prominences'][i]
                time = data.time[p] # Approximate since we shifted in main script but here raw
                print(f"    Peak {i}: Height={h:.4f}, Prom={prom:.4f}, TimeIdx={p}")
                
        except Exception as e:
            print(f"Error reading {fname}: {e}")

if __name__ == "__main__":
    debug_prominence()
