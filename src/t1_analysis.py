import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from typing import List, Tuple, Dict, Optional
import sys
import re

# Ensure we can import loader
try:
    from loader import get_loader
except ImportError:
    sys.path.append(str(Path(__file__).parent))
    from loader import get_loader

def exponential_decay(t, A, T1):
    return A * np.exp(-t / T1)

def recovery_model(t, A, B, T1, C):
    # Fit the magnitude of the recovery curve
    return np.abs(A * (1 - B * np.exp(-t / T1)) + C)

def extract_delay_from_filename(filename: str) -> float:
    """
    Extract a numeric delay value from the filename.
    Assumes filename contains a number (e.g., '100.csv' -> 100.0).
    """
    # Simple extraction: find first number sequence?
    # Or just try casting stem to float?
    stem = Path(filename).stem
    # Remove common prefixes/suffixes if needed
    # 'n100,tau0.019' -> 0.019?
    # '100' -> 100
    
    # Strategy 1: Regex finding float
    # Look for tau value first?
    match_tau = re.search(r'tau([0-9]+\.?[0-9]*)', stem)
    if match_tau:
        return float(match_tau.group(1))
        
    # Strategy 2: Just finding all numbers and taking the largest/first?
    # '100' -> ['100']
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", stem)
    if numbers:
        # If 'n1', '100' -> n1 is folder usually. Filename '100' -> 100.
        # If filename is just a number, take it.
        try:
            return float(numbers[-1]) # Take the last number likely? 'n100' -> 100.
        except:
            pass
            
    # Fallback: maintain index-based monotonic time if parsing fails?
    return 0.0

def analyze_single_t1_file(file_path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Process a single T1 CSV file.
    Returns: (peak_times, peak_amps, max_val_for_normalization)
    """
    loader = get_loader(file_path)
    data = loader.load(file_path)
    
    # 1. Estimate and Remove DC Offset
    # Assuming the signal is mostly baseline with sparse peaks, median is a robust estimator of DC level.
    dc_offset = np.median(data.signal)
    data.signal = data.signal - dc_offset
    
    # 2. Find Global Max (Time Zero) after DC correction
    # Note: Global Max might change slightly if offset was huge, but usually fine.
    # We use ABSOLUTE signal for finding the "Pulse" if it's the strongest event?
    # But usually Pulse is positive? Let's check abs max.
    abs_signal = np.abs(data.signal)
    max_idx = np.argmax(abs_signal)
    max_time = data.time[max_idx]
    # We store the SIGNED max val just in case, but for peaks we use Abs.
    max_val = abs_signal[max_idx]
    
    # 3. Shift Time and Slice
    time_shifted = data.time - max_time
    mask = time_shifted >= 0
    t_slice = time_shifted[mask]
    s_slice = data.signal[mask] # Signed slice
    s_abs = abs_signal[mask]    # Abs slice for peak finding
    
    # 3. Find Peaks on ABSOLUTE Signal (Magnitude Mode)
    # T1 Inversion Recovery echoes can be negative. 
    # capturing magnitude ensures we see the echo even if inverted.
    s_abs = np.abs(s_slice)
    
    # Parameters tuned based on T2, likely reasonable for T1 echoes too
    # User Request: "peaks which myst be at least hight 2 ... look for more prominence"
    # AND "peaks in the water T1 add peak must be at higher than 0.05 * max(all)"
    
    # Dynamic Threshold: 
    # 1. Minimum absolute floor: 3.0V (to kill 2.4V noise in small signals)
    # 2. Relative floor: 0.05 * Max (to kill 4.0V noise in large 120V signals)
    dynamic_thresh = max(3.0, 0.05 * max_val)
    
    peaks, _ = find_peaks(
        s_abs,
        height=dynamic_thresh,
        distance=200,        
        prominence=dynamic_thresh 
    )
    
    # Ensure Global Max (index 0 in slice) is included
    if 0 not in peaks:
        peaks = np.insert(peaks, 0, 0)
        
    # 4. Selection: Peak 0 and Peak -1 (Last)
    # Must have at least 2 peaks (Pulse and at least one Echo)
    if len(peaks) < 2:
        return None, None, None, None, None, None

    selected_indices = [peaks[0], peaks[-1]]
        
    peak_times = t_slice[selected_indices]
    # Return AMPLITUDE (Magnitude) of the peaks
    peak_amps = s_abs[selected_indices]
    
    return peak_times, peak_amps, max_val, t_slice, s_abs, selected_indices

def analyze_t1_folder(folder_path: str, save_dir: str = None):
    folder = Path(folder_path)
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    csv_files = sorted(list(folder.glob("*.csv")))
    if not csv_files:
        print(f"No CSV files found in {folder}")
        return
        
    print(f"Analyzing {len(csv_files)} files in {folder}")
    
    # Data collection for IR Fit
    delays = []
    norm_amps = []
    
    # For plotting raw traces
    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)
        fig_raw, ax_raw = plt.subplots(figsize=(10, 6))
        ax_raw.set_title(f"T1 Raw Signals - {folder.name}")
        ax_raw.set_xlabel("Time (s)")
        ax_raw.set_ylabel("Signal")
        colors = plt.cm.jet(np.linspace(0, 1, len(csv_files)))

    # 1. Iterate and Extract
    file_data_list = []
    
    for i, f in enumerate(csv_files):
        try:
            # Analyze Single File
            p_times, p_amps, max_val, t_slice, s_slice, p_indices = analyze_single_t1_file(f)
            
            if p_times is None:
                print(f"Skipping {f.name}: Not enough peaks found.")
                continue
                
            # If we are here, we have at least 2 peaks (Pulse and Last Echo)
            # Pulse is index 0, Echo is index -1 in p_amps
            amp_pulse = p_amps[0]
            amp_echo = p_amps[-1]
            
            # Normalize: "normalize all raw data for the fits by the max value of each graph"
            # This means Echo / Pulse (Max)
            norm_amp = amp_echo / amp_pulse
            fit_amp = norm_amp
            
            # Extract Delay
            delay_val = extract_delay_from_filename(f.name)
            
            delays.append(delay_val)
            norm_amps.append(fit_amp)
            
            file_data_list.append({
                'file': f.name,
                'delay': delay_val,
                'fit_amp': fit_amp,
                't_slice': t_slice,
                's_slice': s_slice,
                'col': colors[i] if save_dir else None
            })
            
            if save_dir:
                ax_raw.plot(t_slice, s_slice, alpha=0.3, color=colors[i], linewidth=0.5)
                # Mark First Peak (Pulse)
                ax_raw.plot(p_times[0], p_amps[0], 'v', color=colors[i], markersize=4, alpha=0.8)
                # Mark Last Peak (Echo)
                ax_raw.plot(p_times[-1], p_amps[-1], 'x', color=colors[i], markersize=6, markeredgewidth=1.5)

        except Exception as e:
            print(f"Error processing {f.name}: {e}")

    if save_dir:
        fig_raw.savefig(save_path / f"t1_raw_signals_{folder.name}.png")
        plt.close(fig_raw)

    # 2. Sort by Delay
    # Ensure monotonic order
    combined = sorted(zip(delays, norm_amps), key=lambda x: x[0])
    if not combined:
        return {"error": "No valid data extracted"}
        
    sorted_delays, sorted_amps = zip(*combined)
    sorted_delays = np.array(sorted_delays)
    sorted_amps = np.array(sorted_amps)
    
    # 3. Find Min Peak (Null Point)
    min_idx = np.argmin(sorted_amps)
    min_amp = sorted_amps[min_idx]
    min_delay = sorted_delays[min_idx]
    
    print(f"Min Peak (approx Null) at Delay={min_delay}, Amp={min_amp:.4f}")
    
    # 4. Slicing logic: "ignore point before the min point"
    # Slice [min_idx:]
    rec_delays = sorted_delays[min_idx:]
    rec_amps = sorted_amps[min_idx:]
    
    # Fallback: If slicing leaves too few points (e.g. pre-null monotonic case), use all.
    if len(rec_delays) < 3:
        print("Warning: Slicing from min point leaves too few points. Using all data.")
        rec_delays = sorted_delays
        rec_amps = sorted_amps
    
    # Check if we have enough points
    if len(rec_delays) > 3: 
        try:
            # Shift time so t=0 is the first delay? 
            # Or just fit vs absolute delay if delays are '100', '200' etc.
            t_fit_input = rec_delays
            
            # Estimate Guess for Normalised Data
            # Max amp is now normalized (e.g. 0.4, 0.5)
            # A+C might be around max(rec_amps)
            y_max = np.max(rec_amps)
            y_min = np.min(rec_amps)
            
            # Simple robust guess
            p0_A = y_max 
            p0_C = 0.0 # Min amplitude of normalized signal should be close to 0 ideal null
            p0_B = 2.0   
            p0_T1 = np.mean(t_fit_input)
            
            p0 = [p0_A, p0_B, p0_T1, p0_C]
            
            # Bounds
            lower_bounds = [0, 0, 0, -np.inf]
            upper_bounds = [np.inf, 10, np.inf, np.inf]
            
            popt, pcov = curve_fit(recovery_model, t_fit_input, rec_amps, p0=p0, bounds=(lower_bounds, upper_bounds))
            A_fit, B_fit, T1_fit, C_fit = popt
            T1_err = np.sqrt(np.diag(pcov))[2] 
            print(f"IR Fit: T1={T1_fit:.4f} +/- {T1_err:.4f}, A={A_fit:.2f}, B={B_fit:.2f}, C={C_fit:.2f}")
        except Exception as e:
            print(f"Fit failed: {e}")
            popt = None
    else:
        print("Not enough points for IR fit (need > 3).")

    # 6. Plot Analysis Curve
    if save_dir:
        fig_an, ax_an = plt.subplots(figsize=(8, 6))
        ax_an.set_title(f"T1 Recovery Analysis - {folder.name}")
        ax_an.set_xlabel("Delay Parameter")
        ax_an.set_ylabel("Normalized Echo Amplitude")
        
        # Plot Data
        ax_an.plot(sorted_delays, sorted_amps, 'bo', label='Data')
        
        # Highlight Min
        ax_an.plot(min_delay, min_amp, 'rx', markersize=10, label='Min Amp')
        
        # Plot Fit
        if popt is not None:
            # Smooth line
            t_plot = np.linspace(np.min(sorted_delays), np.max(sorted_delays), 100)
            y_fit = recovery_model(t_plot, *popt)
            ax_an.plot(t_plot, y_fit, 'g--', linewidth=2, label='Fit: $|A(1-Be^{-t/T_1})+C|$')
            
            stats_text = f"$T_1 = {T1_fit:.4f} \pm {T1_err:.4f}$"
            ax_an.text(0.5, 0.2, stats_text, transform=ax_an.transAxes, 
                       fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
            
        ax_an.legend()
        fig_an.savefig(save_path / f"t1_analysis_{folder.name}.png")
        plt.close(fig_an)
        print(f"Saved analysis plot to {save_path}")

    return {
        "folder": folder.name,
        "T1": T1_fit,
        "error": T1_err
    }

def find_and_analyze_all_t1(root_path: str):
    """
    Find 'T1' folders and inside them analyze subfolders with CSVs?
    Structure 1: data/T1/n1/*.csv
    Structure 2: data/Water/T1/*.csv (Note: Check if this T1 has subfolders or just files)
    
    We need to be flexible.
    Strategy: Find 'T1' folder. 
    If 'T1' contains CSVs directly -> analyze 'T1'.
    If 'T1' contains subfolders with CSVs -> analyze subfolders.
    """
    root = Path(root_path)
    # Find all folders named 'T1'
    t1_folders = [p for p in root.rglob("T1") if p.is_dir()]
    
    for t1_folder in t1_folders:
        print(f"\nChecking T1 folder: {t1_folder}")
        
        # Check if it has CSVs directly
        csvs = list(t1_folder.glob("*.csv"))
        if len(csvs) > 0:
            print(f"  Found {len(csvs)} CSVs directly in {t1_folder.name}")
            # Save results to 'results_Parent_T1'
            parent_name = t1_folder.parent.name
            save_dir = f"results_{parent_name}_T1"
            analyze_t1_folder(t1_folder, save_dir=save_dir)
        else:
            # Check subdirectories (e.g., n1, n2...)
            subdirs = [d for d in t1_folder.iterdir() if d.is_dir()]
            for subdir in subdirs:
                sub_csvs = list(subdir.glob("*.csv"))
                if len(sub_csvs) > 0:
                    print(f"  Found {len(sub_csvs)} CSVs in subdirectory {subdir.name}")
                    # Save results to 'results_Parent_T1_Subdir'
                    parent_name = t1_folder.parent.name
                    save_dir = f"results_{parent_name}_T1_{subdir.name}"
                    analyze_t1_folder(subdir, save_dir=save_dir)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        root_folder = sys.argv[1]
    else:
        root_folder = "data"
        if not Path(root_folder).exists():
             root_folder = r"f:\learning\New folder\nmr\NMRMINE\data"
             
    find_and_analyze_all_t1(root_folder)
