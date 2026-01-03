
from pathlib import Path
import sys

# Add src to path
sys.path.append("src")
from t2_analysis import analyze_single_file

    files_to_check = [
        Path(r"f:\learning\New folder\nmr\NMRMINE\data\T2\450.csv"),
        Path(r"f:\learning\New folder\nmr\NMRMINE\data\T2\400.csv")
    ]
    
    for p in files_to_check:
        if p.exists():
            print(f"--- Analyzing {p.name} with current t2_analysis.py ---")
            res = analyze_single_file(p)
            print(f"Max Value: {res['max_val']}")
            print(f"Selected Peak Times: {res['peak_times'][:5] if len(res['peak_times']) > 5 else res['peak_times']}")
            print(f"Selected Peak Amps: {res['peak_amps'][:5] if len(res['peak_amps']) > 5 else res['peak_amps']}")
