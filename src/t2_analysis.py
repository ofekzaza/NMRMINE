
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from typing import List, Tuple, Dict, Optional
import sys

# Add src to path if needed (though usually relative imports are better if in package)
# Assuming run from root or src is in path.
try:
    from loader import get_loader
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(str(Path(__file__).parent))
    from loader import get_loader

def exponential_decay(t, A, T2):
    return A * np.exp(-t / T2)

def analyze_single_file(file_path: Path) -> Dict:
    """
    Load and process a single T2 CSV file.
    Returns dictionary with processing results.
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
    
    # 3. Find Peaks
    # Threshold: 20% of max
    height_threshold = 0.15 * max_val
    # Distance: roughly estimate based on data? Or just let find_peaks handle it.
    # We want local maxima.
    peak_indices, properties = find_peaks(
        s_slice, 
        height=height_threshold,
        distance=200,          # Added distance
        prominence=0.1 * max_val  # Increased prominence to filter ringing
    )
    
    # Ensure the first point (max at t=0) is included
    if 0 not in peak_indices:
        peak_indices = np.insert(peak_indices, 0, 0)
    
    # User Request: "detect 3 peaks, and choose the first and the last if the second and the third are about same height"
    # Indices: 0 (Max), 1 (Echo 1), 2 (Echo 2) ...
    # Logic: If >= 3 peaks, compare amp(1) and amp(2). If similar, take [0, 2]. Else take [0, 1].
    
    final_indices = []
    if len(peak_indices) >= 3:
        amp1 = s_slice[peak_indices[1]]
        amp2 = s_slice[peak_indices[2]]
        
        # Check similarity (e.g., within 20%)
        # "about same height"
        ratio = amp2 / amp1 if amp1 != 0 else 0
        
        if ratio >= 0.6: 
            # If Peak 2 is similar to or larger than Peak 1 (ratio >= 0.6), prefer Peak 2
            # This handles cases where P2 >> P1 (e.g. 200.csv) and P2 ~ P1 (e.g. 400.csv)
            final_indices = [peak_indices[0], peak_indices[2]]
        else:
            # Otherwise, P1 is significantly dominant, so standard decay P1 > P2
            final_indices = peak_indices[:2]
    elif len(peak_indices) == 2:
        final_indices = peak_indices
    else:
        # Only max or none?
        final_indices = peak_indices[:1] # Just max
        
    peak_times = t_slice[final_indices]
    peak_amps = s_slice[final_indices]
    
    return {
        "file_name": file_path.name,
        "raw_time": data.time,
        "raw_signal": data.signal,
        "aligned_time": t_slice,
        "aligned_signal": s_slice,
        "peak_times": peak_times,
        "peak_amps": peak_amps,
        "max_val": max_val
    }

def fit_peaks(peak_times, peak_amps):
    """
    Fit peaks to A * exp(-t/T2).
    """
    try:
        # Initial guess: A = max(peak_amps), T2 = time when signal drops to 1/e
        p0 = [np.max(peak_amps), np.mean(peak_times) if len(peak_times) > 1 else 1.0]
        # Bounds: A > 0, T2 > 0
        popt, pcov = curve_fit(exponential_decay, peak_times, peak_amps, p0=p0, bounds=(0, np.inf))
        return popt, pcov
    except Exception as e:
        print(f"Fit failed: {e}")
        return None, None

def analyze_t2_folder(folder_path: str, save_dir: str = None):
    """
    Analyze all CSV files in a folder for T2 relaxation.
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    csv_files = list(folder.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {folder}")
        return

    print(f"Found {len(csv_files)} files in {folder}")
    
    results = []
    
    # Prepare Figure
    # Single unified plot: Aligned Signals + Peaks + Global Fit
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    ax1.set_title(f"T2 Analysis - {folder.name}")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Signal")
    
    # We will use this list to collect all peaks for the global fit
    all_peak_times = []
    all_peak_amps = []

    for csv_file in csv_files:
        print(f"Processing {csv_file.name}...")
        try:
            res = analyze_single_file(csv_file)
            
            # Plot raw aligned data
            line = ax1.plot(res["aligned_time"], res["aligned_signal"], label=res["file_name"], alpha=0.5, linewidth=1)
            color = line[0].get_color()
            
            # Plot peaks on the same graph
            # Use 'o' for selected peaks to make them visible
            ax1.plot(res["peak_times"], res["peak_amps"], "o", color=color, markersize=6) # removed label to avoid clutter
            
            # Collect for global fit
            all_peak_times.extend(res["peak_times"])
            all_peak_amps.extend(res["peak_amps"])
            
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")

    # Global Fit
    if all_peak_times:
        print("Performing global fit on all gathered peaks...")
        all_peak_times = np.array(all_peak_times)
        all_peak_amps = np.array(all_peak_amps)
        
        popt, pcov = fit_peaks(all_peak_times, all_peak_amps)
        
        if popt is not None:
            A, T2 = popt
            perr = np.sqrt(np.diag(pcov))
            T2_err = perr[1] if len(perr) > 1 else np.inf
            
            print(f"Global Fit: T2 = {T2:.4f} +/- {T2_err:.4f}")
            
            # Plot fit line
            # Extend time a bit
            t_max = np.max(all_peak_times)
            t_fit = np.linspace(0, t_max * 1.2, 200)
            
            # Make fit line distinct (black dashed, thick)
            ax1.plot(t_fit, exponential_decay(t_fit, *popt), "k--", linewidth=2.5, label=f"Global Fit")
            
            # Add text box with T2 stats
            stats_text = f"$T_2 = {T2:.4f} \pm {T2_err:.4f}$ s"
            # Place text in upper right
            ax1.text(0.95, 0.95, stats_text, transform=ax1.transAxes, 
                     fontsize=14, verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            results.append({
                "type": "global_fit",
                "T2": T2,
                "T2_err": T2_err,
                "A": A
            })
        else:
            print("Global fit failed")

    ax1.legend(loc='upper right', bbox_to_anchor=(1, 0.85)) # moved legend slightly down to make room for text
    
    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)
        # Save as single unified plot
        fig1.savefig(save_path / f"t2_analysis_{folder.name}.png", dpi=150)
        print(f"Plots saved to {save_path}")
    
    # Return results (or verify here)
    return results
    
    # Return results (or verify here)
    return results

if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
        analyze_t2_folder(folder, save_dir="results_t2")
    else:
        print("Usage: python t2_analysis.py <folder_path>")
