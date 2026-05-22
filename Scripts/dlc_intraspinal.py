import numpy as np
import os
import glob
import re
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt

def circular_mean(angles):
    angles = np.array(angles)
    return np.arctan2(np.nanmean(np.sin(angles)), np.nanmean(np.cos(angles)))


def find_dlc_npy(root, subfolders):

    print("Searching Base Path:", root)

    npy_files_unsorted = []

    for subfolder in subfolders:

        pattern = os.path.join(root, subfolder, "allProfiles", "*.npy")
        print("Pattern:", pattern)

        files = glob.glob(pattern)
        npy_files_unsorted.extend(files)

    print(f"\nFound {len(npy_files_unsorted)} NPY files")

    def extract_p_number(filepath):
        filename = os.path.basename(filepath)
        match = re.search(r"p(\d+)", filename)
        if match:
            return int(match.group(1))
        return -1

    npy_files_sorted = sorted(npy_files_unsorted, key=extract_p_number)

    grouped_files = defaultdict(list)

    for f in npy_files_sorted:
        filename = os.path.basename(f)
        match = re.search(r"(p\d+)", filename)

        if match:
            p_id = match.group(1)
        else:
            p_id = "unknown"

        grouped_files[p_id].append(f)

    print("\nTimepoints found:", len(grouped_files))
    print("Timepoint IDs:", list(grouped_files.keys()))

    return npy_files_sorted, grouped_files


def extract_phase_data(grouped_files):

    rows = []

    for timepoint, files in grouped_files.items():

        for f in files:

            file_name = os.path.basename(f)

            data = np.load(f, allow_pickle=True)

            if isinstance(data, np.ndarray) and data.dtype == object:
                data = data.item()
                    
            if isinstance(data, dict):

                print("\nKeys found:\n")

                for key, value in data.items():

                    if isinstance(value, np.ndarray):
                        print(f"{key} | ndarray | shape={value.shape}")
                    else:
                        print(f"{key} | {type(value)}")

            else:
                print("WARNING: File does not contain a dictionary.")
                print("Type:", type(data))

            row = {}

            row["timepoint"] = timepoint
            row["file"] = file_name

            row["phi_h_mean"] = circular_mean(data["phi_h"])
            row["R_h"] = data["R_h"]

            row["phi_f_mean"] = circular_mean(data["phi_f"])
            row["R_f"] = data["R_f"]

            row["phi_xR_mean"] = circular_mean(data["phi_xR"])
            row["R_xR"] = data["R_xR"]

            row["phi_xL_mean"] = circular_mean(data["phi_xL"])
            row["R_xL"] = data["R_xL"]

            rows.append(row)

    df = pd.DataFrame(rows)

    # Convert radians to degrees
    df["phi_h_deg"] = np.degrees(df["phi_h_mean"])
    df["phi_f_deg"] = np.degrees(df["phi_f_mean"])
    df["phi_xR_deg"] = np.degrees(df["phi_xR_mean"])
    df["phi_xL_deg"] = np.degrees(df["phi_xL_mean"])

    # Extract numeric timepoint
    df["timepoint_num"] = df["timepoint"].str.extract(r'(\d+)').astype(int)

    # Hindlimb alternation index
    df["hind_alternation"] = 1 - np.abs(np.cos(df["phi_h_mean"]))

    # Summary per ALS timepoint
    phase_summary = df.groupby("timepoint_num").mean(numeric_only=True)

    print("\nPhase Summary:")
    print(phase_summary)

    return df, phase_summary

def plot_phase_per_timepoint(df, timepoint_column="timepoint_num", phase_column="phi_h_deg"):
    """
    Plots a polar phase plot for each ALS timepoint showing hindlimb alternation,
    with 0° at the top and 180° at the bottom.
    """

    unique_timepoints = sorted(df[timepoint_column].unique())

    n_timepoints = len(unique_timepoints)
    n_cols = 3  # subplots per row
    n_rows = int(np.ceil(n_timepoints / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows),
                             subplot_kw={'projection': 'polar'})
    axes = axes.flatten()  # flatten for easy indexing

    for i, tp in enumerate(unique_timepoints):

        ax = axes[i]

        # Extract phases for this timepoint
        phases_deg = df[df[timepoint_column] == tp][phase_column].values
        phases_deg = phases_deg[np.isfinite(phases_deg)]  # remove NaNs

        if len(phases_deg) == 0:
            continue

        # Convert to radians, wrap 0-360
        theta = np.deg2rad(phases_deg % 360)

        # Scatter points (small random radius for visibility)
        r = 0.7 + 0.3*np.random.rand(len(theta))
        ax.scatter(theta, r, alpha=0.6, s=50, color="tab:blue", label="Trials")

        # Mean vector
        complex_mean = np.mean(np.exp(1j * theta))
        R = np.abs(complex_mean)
        mean_theta = np.angle(complex_mean)
        if mean_theta < 0:
            mean_theta += 2*np.pi

        ax.plot([mean_theta, mean_theta], [0, R], linewidth=4, color="black", label="Mean Phase")

        mean_theta_deg = np.degrees(mean_theta)
        if mean_theta_deg < 0:
            mean_theta_deg += 360

        # Axes styling
        ax.set_title(f"Timepoint p{tp}\nR={R:.2f}\nMean Phase={mean_theta_deg:.1f}°")

        ax.set_rticks([])  # hide radial ticks

        # --- THE KEY PART ---
        ax.set_theta_zero_location("N")   # 0° at top
        ax.set_theta_direction(-1)        # clockwise
        ax.set_thetagrids(range(0, 360, 45))  # optional: grid lines every 45°

    # Hide unused axes if any
    for j in range(i+1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()


def phase_overtimepoints(df, timepoint_column="timepoint_num", phase_column="phi_h_deg"):
    """
    Plots mean phase (degrees) and phase vector length R over timepoints in two separate plots.
    """
    unique_timepoints = sorted(df[timepoint_column].unique())
    
    mean_phases = []
    R_values = []

    for tp in unique_timepoints:
        phases_deg = df[df[timepoint_column] == tp][phase_column].values
        phases_deg = phases_deg[np.isfinite(phases_deg)]  # remove NaNs

        if len(phases_deg) == 0:
            mean_phases.append(np.nan)
            R_values.append(np.nan)
            continue

        theta = np.deg2rad(phases_deg % 360)
        complex_mean = np.mean(np.exp(1j * theta))
        R = np.abs(complex_mean)
        mean_theta = np.angle(complex_mean)
        if mean_theta < 0:
            mean_theta += 2*np.pi

        mean_phases.append(np.degrees(mean_theta))
        R_values.append(R)

    # --- Plot 1: Mean Phase ---
    plt.figure(figsize=(8,4))
    plt.plot(unique_timepoints, mean_phases, marker='o', color="tab:blue", label="Mean Phase")
    plt.xlabel("Timepoint")
    plt.ylabel("Mean Phase (deg)")
    plt.ylim(0, 360)
    plt.title("Mean Phase Across Timepoints")
    plt.grid(True)
    plt.legend(fontsize='x-small')
    plt.tight_layout()
    plt.show()

    # --- Plot 2: Phase Vector Length R ---
    plt.figure(figsize=(8,4))
    plt.plot(unique_timepoints, R_values, marker='s', color="tab:red", label="R")
    plt.xlabel("Timepoint")
    plt.ylabel("Phase Vector Length R")
    plt.ylim(0, 1)
    plt.title("Phase Vector Length (R) Across Timepoints")
    plt.grid(True)
    plt.legend(fontsize='x-small')
    plt.tight_layout()
    plt.show()

    # Return summary if needed
    summary_df = pd.DataFrame({
        timepoint_column: unique_timepoints,
        "mean_phase_deg": mean_phases,
        "R": R_values
    })
    return summary_df

def return_headers():

    return 


def main():

    intraspinal_base_path = r"/mnt/d/Users/ag399/Dissertation/Experimental_DLC/Dissertation_Data_Intraspinal/Intraspinal/folder_with_reanalysis_of_the_lacking_videos"

    subfolders = [
        "ventral-reanalysis-2023-08-09",
        "rest_p_ventral_p40_77_70-2023-08-10"
    ]

    npy_files_sorted, grouped_files = find_dlc_npy(intraspinal_base_path, subfolders)

    df, phase_summary = extract_phase_data(grouped_files)

    # Assuming your df from previous pipeline:
    plot_phase_per_timepoint(df, timepoint_column="timepoint_num", phase_column="phi_h_deg")
    
    summary_df = phase_overtimepoints(df, timepoint_column="timepoint_num", phase_column="phi_h_deg")
  
    print(summary_df)



if __name__ == "__main__":
    print("[INFO] Running intraspinal inspection script")
    main()