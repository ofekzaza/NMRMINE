
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from typing import List, Tuple, Dict, Optional
import sys

# Ensure we can import loader
try:
    from loader import get_loader
except ImportError:
    sys.path.append(str(Path(__file__).parent))
    from loader import get_loader

def exponential_decay(t, A, T2):
    return A * np.exp(-t / T2)

def analyze_multiple_echo_file(file_path: Path, save_dir: str = None) -> Dict:
    """
    Analyze a single CSV file containing multiple echoes (T2 Multiple).
    """
    loader = get_loader(file_path)
    data = loader.load(file_path)
    
    # 1. Find Global Max (Time Zero)
    max_idx = np.argmax(data.signal)
    max_time = data.time[max_idx]
    max_val = data.signal[max_idx]
    
    # 2. Shift Time and Slice
    time_shifted = data.time - max_time
    # Slice from max onwards
    mask = time_shifted >= 0
    t_slice = time_shifted[mask]
    s_slice = data.signal[mask]
    
    # 3. Find All Potential Peaks
    # Loose parameters to catch all candidates
    peaks_all, _ = find_peaks(
        s_slice,
        height=0.05 * max_val, # Catch small tail echoes
        distance=50,          # Minimum distance between echoes
        prominence=0.05 * max_val
    )
    
    # Ensure Global Max is in there
    if 0 not in peaks_all:
        peaks_all = np.insert(peaks_all, 0, 0)
        
    # 4. Filter for Monotonic Decay
    # logic: "peaks should be ordered from highest to lowest so if you find a peak 
    # and after him there is an higher peak the one you found is probaly an harmonic or noise"
    
    # We iterate from the *end* (last peak) to the *start*.
    # We keep a peak only if it's larger than the max amplitude seen so far from the right.
    # Actually, that ensures the *kept* peaks are strictly increasing from right to left (decaying from left to right).
    # But wait, if we have [100, 20, 80], iterating from right:
    # 80: max=80, keep.
    # 20: 20 < 80, discard.
    # 100: 100 > 80, keep.
    # Result: [100, 80]. This removes the dip (20).
    # This matches "if you find a peak (20) and after him there is an higher peak (80), the one you found (20) is noise".
    
    valid_indices = []
    max_amp_so_far = -1.0
    
    # Iterate backwards
    for idx in reversed(peaks_all):
        amp = s_slice[idx]
        if amp > max_amp_so_far:
            valid_indices.append(idx)
            max_amp_so_far = amp
            
    # Reverse back to time order
    valid_indices = sorted(valid_indices)
    
    peak_times = t_slice[valid_indices]
    peak_amps = s_slice[valid_indices]
    
    print(f"File: {file_path.name}")
    print(f"  Found {len(peaks_all)} raw peaks.")
    print(f"  Selected {len(valid_indices)} monotonic peaks.")
    
    # 5. Fit
    try:
        if len(peak_times) > 1:
            p0 = [max_val, np.mean(peak_times)]
            popt, pcov = curve_fit(exponential_decay, peak_times, peak_amps, p0=p0, bounds=(0, np.inf))
            A_fit, T2_fit = popt
            perr = np.sqrt(np.diag(pcov))
            T2_err = perr[1]
            print(f"  Fit: T2={T2_fit:.4f} +/- {T2_err:.4f}")
        else:
            popt = None
            T2_fit, T2_err = np.nan, np.nan
    except Exception as e:
        print(f"  Fit failed: {e}")
        popt = None
        T2_fit, T2_err = np.nan, np.nan

    # 6. Plot
    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title(f"T2 Multiple Echo Analysis - {file_path.name}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Signal")
        
        # Plot aligned signal
        ax.plot(t_slice, s_slice, label="Signal", alpha=0.6, color='blue')
        
        # Plot selected peaks
        ax.plot(peak_times, peak_amps, "rx", label="Selected Peaks", markersize=8)
        
        # Plot dismissed peaks (optional, for debug visual)
        dismissed = list(set(peaks_all) - set(valid_indices))
        if dismissed:
            ax.plot(t_slice[dismissed], s_slice[dismissed], "ko", label="Dismissed (Non-monotonic)", alpha=0.3, markersize=4)

        # Plot Fit
        if popt is not None:
            t_fit = np.linspace(0, np.max(peak_times)*1.1, 200)
            ax.plot(t_fit, exponential_decay(t_fit, *popt), "k--", linewidth=2, label="Fit")
            
            stats_text = f"$T_2 = {T2_fit:.4f} \pm {T2_err:.4f}$ s"
            ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
                     fontsize=12, verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.legend()
        fig.savefig(save_path / f"t2_multiple_{file_path.stem}.png")
        plt.close(fig)
        print(f"  Saved plot to {save_path}")

    return {
        "file": file_path.name,
        "T2": T2_fit,
        "error": T2_err
    }

def analyze_t2_multiple_folder(folder_path: str, save_dir: str = "results_t2_multiple"):
    folder = Path(folder_path)
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    csv_files = sorted(list(folder.glob("*.csv")))
    if not csv_files:
        print(f"No CSV files found in {folder}")
        return
        
    results = []
    for f in csv_files:
        res = analyze_multiple_echo_file(f, save_dir)
        results.append(res)
    
    # Save Summary CSV
    if save_dir and results:
        save_path = Path(save_dir)
        summary_file = save_path / "summary_results.csv"
        
        with open(summary_file, "w") as f:
            f.write("Filename,T2,Error\n")
            for r in results:
                f.write(f"{r['file']},{r['T2']},{r['error']}\n")
        
        print(f"Summary saved to {summary_file}")

    return results

def find_and_analyze_all(root_path: str):
    """
    Find all folders named 'T2_Multiple' inside root_path and analyze them.
    Results are saved to 'results_<ParentName>_T2_Multiple'.
    """
    root = Path(root_path)
    if not root.exists():
        print(f"Root path not found: {root}")
        return

    # Find all directories named 'T2_Multiple'
    # rglob is recursive glob
    target_folders = [p for p in root.rglob("T2_Multiple") if p.is_dir()]
    
    if not target_folders:
        print(f"No 'T2_Multiple' folders found in {root}")
        return
        
    print(f"Found {len(target_folders)} 'T2_Multiple' folders: {[str(f) for f in target_folders]}")
    
    for folder in target_folders:
        # Determine a unique save directory
        # Example: data/Water/T2_Multiple -> results_Water_T2_Multiple
        # Example: data/T2_Multiple -> results_data_T2_Multiple (or just results_T2_Multiple)
        
        parent_name = folder.parent.name
        if parent_name == "data": # generic parent
             save_dir_name = "results_T2_Multiple"
        else:
             save_dir_name = f"results_{parent_name}_T2_Multiple"
             
        print(f"\n--- Processing {folder} -> {save_dir_name} ---")
        analyze_t2_multiple_folder(folder, save_dir=save_dir_name)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        root_folder = sys.argv[1]
    else:
        # Default to 'data' folder in project content
        # Assuming script run from project root or src
        # Try to find 'data' relative to current working dir
        root_folder = "data"
        if not Path(root_folder).exists():
            # Fallback for debugging
            root_folder = r"f:\learning\New folder\nmr\NMRMINE\data"
        
    find_and_analyze_all(root_folder)
