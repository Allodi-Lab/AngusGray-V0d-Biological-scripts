import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import re
from collections import defaultdict
import pandas as pd
import matplotlib.patches as mpatches
import csv

# =============================================================================
# SETTINGS — edit these
# =============================================================================

ROOT_PATH = r"/mnt/d/Users/ag399/Dissertation/Experimental_DLC/Dissertation_Data_Systemic/Systemic/Ventral_videos_compressed_analysis_from_gaitanalysis_software/labels-2/labels"
SAVE_PATH = r"/mnt/d/Users/ag399/Dissertation/Kinematic_DLC_scripts/Systemic_Output"


# comment them out if you dont want it. p49 , p56, p63, p70, p77, p84, p91, p98, p105, p112 
TARGET_TIMEPOINTS  = {"p49","p63","p112"}
CONFIDENCE_THRESH  = 0.95
FPS                = 152

# Smoothing factor for raw coordinate smoothing (matches reference smFactor / speedSmFactor).
# Applied as a moving-average convolution on the raw x coordinates before
# stride/phase computation — this is the reference pipeline's filtering step.
SM_FACTOR = 5

# Interpolation factor for zero-crossing / cycle detection (matches reference INTERP).
# Up-samples the stride signal for more accurate cycle boundary detection.
INTERP = 4

# Set to True to enable manual input missed-cycle marking per trial.
ENABLE_MANUAL_MARKING = False

# =============================================================================
# Genotype lookup
# =============================================================================

mouse_genotypes = {
    702: "SOD1",     730: "SOD1",     734: "SOD1",     738: "SOD1",
    625: "SOD1",     627: "SOD1",     615: "SOD1",     788: "SOD1",
    700: "WT",       692: "WT",       706: "WT",       708: "WT",
    553: "WT",       555: "WT"
    }

GENOTYPE_ORDER = ["WT","SOD1"]
save_as_svg = 0
save_csv = 1  


# =============================================================================
# Helpers
# =============================================================================

def extract_p_number(filepath):
    match = re.search(r"p(\d+)", os.path.basename(filepath))
    return int(match.group(1)) if match else -1

def extract_dlc_number(filepath):
    match = re.search(r"_(\d)DLC_", os.path.basename(filepath))
    return int(match.group(1)) if match else -1

def extract_mouse_number(filepath):
    match = re.search(r"_(\d+)_", os.path.basename(filepath))
    if not match:
        return -1
    return int(match.group(1))

def extract_timepoint(filepath):
    match = re.search(r"(p\d+)", os.path.basename(filepath))
    return match.group(1) if match else None

# =============================================================================
# Reference utility functions (ported directly from reference codebase)
# =============================================================================

def circular_mean(phi):
    """
    Compute the circular mean and mean resultant length of an array of angles
    (in radians).  Ported directly from reference utils/tools.py::circular_mean.

    Parameters
    ----------
    phi : array-like
        Angles in radians.

    Returns
    -------
    meanPhi : float
        Circular mean angle (radians, [0, 2π]).
    R : float
        Mean resultant length (vector strength), [0, 1].
    """
    phi = np.asarray(phi)
    z   = np.mean(np.exp(1j * phi))
    return float(np.angle(z) % (2 * np.pi)), float(np.abs(z))


def measure_cycles(signal):
    """
    Count zero-crossings and return cycle indices.
    Ported directly from reference utils/tools.py::measureCycles.

    Parameters
    ----------
    signal : 1-D array
        The (already smoothed / interpolated) stride signal.

    Returns
    -------
    n_cycles : int
        Number of complete cycles detected.
    idx : ndarray of int
        Indices of successive zero-crossings (upward).
    """
    # Upward zero crossings: sign flips from negative to positive
    signs = np.sign(signal)
    # Replace 0s with +1 to avoid false crossings at exact zero
    signs[signs == 0] = 1
    crossings = np.where(np.diff(signs) > 0)[0]
    return len(crossings), crossings


def heur_circular(x_axis, stride, s_mean, idx_flag=False):
    """
    Heuristic phase computation — the reference method.

    The stride signal is normalised to [-1, 1] within each detected cycle,
    then the integral under the curve gives the phase:
        phi_i = (4 - trapz(y_i, x_i)) * π/4

    This matches reference bottom/coord.py::heurCircular exactly.

    Parameters
    ----------
    x_axis : 1-D array
        Time axis (seconds), length == len(stride).
    stride : 1-D array
        Relative limb position signal (already smoothed).
    s_mean : float
        IQR-robust mean of the stride signal (unused in computation but
        kept for API parity with the reference).
    idx_flag : bool
        If True, also return the crossing indices.

    Returns
    -------
    phi : ndarray
        Per-cycle phase values (radians).
    R : float
        Mean resultant length.
    mean_phi : float
        Circular mean phase (radians).
    N : int
        Number of cycles detected.
    (idx) : ndarray, only when idx_flag=True
        Zero-crossing indices.
    """
    new_idx = measure_cycles(stride)[1]
    # Normalise entire signal to [-1, 1]
    sig_min, sig_max = stride.min(), stride.max()
    if sig_max - sig_min < 1e-9:          # flat signal — skip
        dummy = np.array([0.0])
        if idx_flag:
            return dummy, 0.0, 0.0, 0, new_idx
        return dummy, 0.0, 0.0, 0
    stride_norm = 2 * (stride - sig_min) / (sig_max - sig_min) - 1
    N = len(new_idx)
    phi = np.zeros(N - 1)

    for i in range(N - 1):
        l_idx = new_idx[i]
        u_idx = new_idx[i + 1]
        y = stride_norm[l_idx:u_idx]
        x = np.linspace(0, 2 * np.pi, len(y))
        phi[i] = (4 - np.trapz(y, x)) * np.pi / 4

        if phi[i] > np.pi:
            phi[i] = 2 * np.pi - phi[i]

    mean_phi, R = circular_mean(phi)

    if idx_flag:
        return phi, R, mean_phi, N, new_idx
    return phi, R, mean_phi, N


def iqr_mean(data):
    """
    Compute the IQR-robust mean (mean of values within [Q1, Q3]).
    Ported from reference utils/tools.py::iqrMean.
    """
    data = np.asarray(data)
    q1, q3 = np.percentile(data, [25, 75])
    mask = (data >= q1) & (data <= q3)
    return float(data[mask].mean()) if mask.any() else float(data.mean())


def smooth(arr, factor):
    """Moving-average smoothing — matches reference np.convolve usage."""
    if factor <= 1:
        return arr
    kernel = np.ones(factor) / factor
    return np.convolve(arr, kernel, mode='valid')

# =============================================================================
# Find & group H5 files into triplets
# =============================================================================

def find_and_group_h5(root):
    """
    Find all H5 files with _1DLC_, _2DLC_, or _3DLC_ in the name.
    Group them by (timepoint, mouse_number).
    """
    print("Searching:", root)
    all_h5 = glob.glob(os.path.join(root, "*.h5"))
    print(f"Total H5 files found: {len(all_h5)}")

    triplets = defaultdict(list)

    for f in sorted(all_h5):
        dlc_num = extract_dlc_number(f)
        if dlc_num not in (1, 2, 3):
            continue
        p_id = extract_timepoint(f)
        if p_id not in TARGET_TIMEPOINTS:
            continue
        mouse_num = extract_mouse_number(f)
        genotype  = mouse_genotypes.get(mouse_num, "Unknown")

        if genotype not in GENOTYPE_ORDER:   # ← add this line
            continue

        key = (p_id, mouse_num)
        triplets[key].append({
            "filepath":     f,
            "dlc_num":      dlc_num,
            "mouse_number": mouse_num,
            "genotype":     genotype,
            "p_id":         p_id,
        })

    print(f"\n{'Timepoint':<10} {'Mouse':<8} {'Genotype':<14} {'DLC files'}")
    print("-" * 48)
    for (p_id, mouse_num), entries in sorted(triplets.items()):
        dlc_nums = sorted([e["dlc_num"] for e in entries])
        genotype = entries[0]["genotype"]
        print(f"{p_id:<10} {mouse_num:<8} {genotype:<14} {dlc_nums}")

        if genotype not in GENOTYPE_ORDER:   
            continue

    print(f"\nTotal unique trials (mouse × timepoint): {len(triplets)}")
    return triplets

# =============================================================================
# Phase calculation — reference heurCircular pipeline
# =============================================================================

def calculate_phase_from_file(entry):
    """
    Load one H5 DLC file, extract hindlimb x coordinates, apply the reference
    smoothing pipeline, then compute inter-limb phase using heur_circular.

    Pipeline (matches reference bottom/coord.py::bodyPosCoord):
      1. Load raw x coords for hindL and hindR.
      2. Apply confidence mask (both limbs must exceed CONFIDENCE_THRESH).
      3. Smooth each coordinate with a moving-average of width SM_FACTOR
         (matches reference smFactor convolution step).
      4. Compute relative stride signal:  hindL_x − hindR_x
         (analogous to reference's bodyPos-hL and bodyPos-hR, but here
         we use the contralateral limb as the reference because there is
         no body-centre marker in the ventral-view files).
      5. Interpolate by INTERP for accurate zero-crossing detection
         (matches reference xAxisNew interpolation).
      6. Run heur_circular to get per-stride phase values and mean phase.

    Returns dict or None on failure.
    """
    filepath  = entry["filepath"]
    mouse_num = entry["mouse_number"]
    genotype  = entry["genotype"]
    p_id      = entry["p_id"]
    dlc_num   = entry["dlc_num"]

    try:
        df = pd.read_hdf(filepath, key="df_with_missing")
    except Exception as ex:
        print(f"  Failed to load {os.path.basename(filepath)}: {ex}")
        return None

    if not isinstance(df.columns, pd.MultiIndex):
        print(f"  Unexpected column format in {os.path.basename(filepath)}")
        return None

    scorer    = df.columns[0][0]
    bodyparts = set(c[1] for c in df.columns)

    if "hindL" not in bodyparts or "hindR" not in bodyparts:
        print(f"  hindL/hindR not found in {os.path.basename(filepath)}")
        return None

    hindL_x   = df[(scorer, "hindL", "x")].values.astype(float)
    hindR_x   = df[(scorer, "hindR", "x")].values.astype(float)
    hindL_lik = df[(scorer, "hindL", "likelihood")].values
    hindR_lik = df[(scorer, "hindR", "likelihood")].values

    # ------------------------------------------------------------------
    # 1. Confidence mask
    # ------------------------------------------------------------------
    valid = (hindL_lik > CONFIDENCE_THRESH) & (hindR_lik > CONFIDENCE_THRESH)
    hindL_x = hindL_x[valid]
    hindR_x = hindR_x[valid]

    if len(hindL_x) < FPS:          # need at least ~1 s of data
        print(f"  Too few valid frames ({valid.sum()}) in {os.path.basename(filepath)}")
        return None

    # ------------------------------------------------------------------
    # 2. Smooth raw coordinates — reference smFactor moving average
    # ------------------------------------------------------------------
    hindL_sm = smooth(hindL_x, SM_FACTOR)
    hindR_sm = smooth(hindR_x, SM_FACTOR)

    # Align lengths after convolution trim
    min_len = min(len(hindL_sm), len(hindR_sm))
    hindL_sm = hindL_sm[:min_len]
    hindR_sm = hindR_sm[:min_len]

    # ------------------------------------------------------------------
    # 3. Relative stride signal (left minus right, matching reference
    #    hLStride / hRStride relative-to-body-position approach)
    # ------------------------------------------------------------------
    stride = hindL_sm - hindR_sm
    s_mean = iqr_mean(stride)

    # ------------------------------------------------------------------
    # 4. Interpolate for better cycle detection — reference INTERP step
    # ------------------------------------------------------------------
    mov_dur   = len(stride) / FPS
    x_axis    = np.linspace(0, mov_dur, len(stride))
    x_new     = np.linspace(0, mov_dur, INTERP * len(stride))
    stride_interp = np.interp(x_new, x_axis, stride)

    # ------------------------------------------------------------------
    # 5. Heuristic circular phase — the reference method
    # ------------------------------------------------------------------
    phi, R, mean_phi, n_cycles = heur_circular(x_new, stride_interp, s_mean)

    if n_cycles < 2:
        print(f"  Too few cycles ({n_cycles}) in {os.path.basename(filepath)}")
        return None

    mean_phase_deg = float(np.degrees(mean_phi) % 360)
    if mean_phase_deg > 180:
        mean_phase_deg = 360 - mean_phase_deg
    vector_strength = float(R)

    # ------------------------------------------------------------------
    # 6. Optional manual missed-cycle marking
    # ------------------------------------------------------------------
    missed_stats = {"n_auto_peaks": None, "n_missed": None,
                    "n_total": None, "perc_missed": None}
    if ENABLE_MANUAL_MARKING:
        missed_stats = _run_manual_marking(
            hindL_sm, hindR_sm, mouse_num, genotype, p_id, dlc_num
        )

    print(f"  {p_id} | Mouse {mouse_num} ({genotype}) | {dlc_num}DLC "
          f"→ phase={mean_phase_deg:.1f}°  R={vector_strength:.3f}  "
          f"cycles={n_cycles}  valid_frames={valid.sum()}")


    return {
        "mean_phase_deg":    mean_phase_deg,
        "vector_strength":   vector_strength,
        "per_stride_phases": phi,
        "n_strides":         n_cycles,
        **missed_stats,
    }


def _run_manual_marking(hindL_sm, hindR_sm, mouse_num, genotype, p_id, dlc_num):
    """
    Interactive ginput step for marking missed cycles.
    Shows the relative stride signal with auto-detected cycles.
    """
    stride = hindL_sm - hindR_sm
    t      = np.arange(len(stride)) / FPS
    n_cycles, crossings = measure_cycles(stride)

    fig, ax = plt.subplots(figsize=(10, 6))

    
    ax.plot(t, stride, color="steelblue", lw=1,
            label="Hindlimb Relative Position (LH-RH)")
    
    if len(crossings):
        ax.scatter(t[crossings], stride[crossings],
                color="orange", s=25, zorder=3,
                label="Detected Cycles")

    ax.set_xlim(0, 5)
    ax.axhline(0, linestyle="--", color="gray", lw=0.8)
    ax.set_xlabel("Time (s)", fontsize=15)
    ax.set_ylabel("Relative Position", fontsize=15)
    ax.set_title(
        f"{p_id}  |  Mouse {mouse_num}  |  {genotype}  |  {dlc_num}DLC\n"
        f"Click on any MISSED cycles, then close this window to continue",
        fontsize=20
    )
    ax.legend(loc="upper right", fontsize=16)
    plt.tight_layout()

    print(f"\n  ── Manual marking: Mouse {mouse_num} | {p_id} | {dlc_num}DLC ──")
    print(f"     Auto-detected cycles : {n_cycles}")
    print(f"     Click missed cycles, then close the window.")

    missed = plt.ginput(n=-1, timeout=0)
    missed_times = [c[0] for c in missed]

    for mt in missed_times:
        ax.axvline(mt, color="red", linestyle="--", alpha=0.75, lw=1.2)
    ax.scatter(missed_times, np.zeros(len(missed_times)),
               color="red", s=60, zorder=4,
               label=f"Missed ({len(missed_times)})")
    ax.legend(loc="upper right")
    fig.canvas.draw()
    plt.pause(0.5)
    
    n_auto   = n_cycles
    n_missed = len(missed_times)
    n_total  = n_auto + n_missed
    perc_missed = (n_missed / n_total * 100) if n_total > 0 else 0.0

    print(f"     Missed marked       : {n_missed}")
    print(f"     Total cycles        : {n_total}")
    print(f"     % missed            : {perc_missed:.1f}%")

    out_name_png = f"relative_pos_{mouse_num}_{p_id}_{dlc_num}.png"
    out_name_svg = f"relative_pos_{mouse_num}_{p_id}_{dlc_num}.svg"

    if save_as_svg == 1:
        full_path = os.path.join(SAVE_PATH, "svg_output", out_name_svg)
     

        fig.savefig(full_path, format='svg',
                    bbox_inches="tight", transparent=True)
        print(f"Saved: {out_name_svg} as SVG")

    elif save_as_svg == 0:
        full_path = os.path.join(SAVE_PATH, "png_output", out_name_png)


        fig.savefig(full_path, dpi=150,
                    bbox_inches="tight")
        print(f"Saved: {out_name_png} as PNG")

    plt.close(fig)



    return {
        "DLC_no":       dlc_num,
        "genotype":     genotype,
        "mouse_num":    mouse_num,
        "n_auto_peaks": n_auto,
        "n_missed":     n_missed,
        "n_total":      n_total,
        "perc_missed":  perc_missed,
    }

# =============================================================================
# Polar plot — one grand-mean arrow + per-DLC dots
# =============================================================================

def plot_polar_genotype_timepoint(results_df, genotype, p_id):
    """
    Polar plot: per-DLC mean-phase dots coloured by mouse, plus ONE
    grand-mean arrow computed directly across all DLC files in this
    genotype × timepoint group.  No per-animal arrows.
    """
    subset = results_df[
        (results_df["genotype"] == genotype) &
        (results_df["p_id"]    == p_id)
    ].copy()

    if subset.empty:
        print(f"  No data for {genotype} {p_id}, skipping plot.")
        return

    mice        = sorted(subset["mouse_number"].unique())
    cmap        = plt.cm.tab10
    mouse_color = {m: cmap(i % 10) for i, m in enumerate(mice)}

    tp_list    = sorted(results_df["p_id"].unique(), key=extract_p_number)
    tp_idx     = tp_list.index(p_id) if p_id in tp_list else 0
    ref_colors = ["goldenrod", "salmon", "mediumorchid", "deepskyblue"]
    group_color = ref_colors[tp_idx % len(ref_colors)]

    fig = plt.figure(figsize=(16, 12))
    ax  = fig.add_subplot(111, projection="polar")
    ax.set_rlim(0, 1.1)
    ax.spines['polar'].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.grid(linewidth=1.2)
    ax.tick_params(axis='x', labelsize=18)

    legend_handles = []

    # Individual per-DLC dots, coloured by mouse
    for mouse in mice:
        mdf    = subset[subset["mouse_number"] == mouse]
        color  = mouse_color[mouse]
        thetas = np.deg2rad(mdf["mean_phase_deg"].values % 360)
        rvals  = 0.75 + 0.15 * np.random.rand(len(thetas))
        ax.scatter(thetas, rvals, color=color, s=80, alpha=0.85,
                   zorder=3, edgecolors="white", linewidths=0.5)
        dlc_labels = "/".join(str(d) + "DLC" for d in sorted(mdf["dlc_num"].values))
        legend_handles.append(
            plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=color, markersize=9,
                       label=f"Mouse {mouse}  [{dlc_labels}]")
        )

    # ONE grand-mean arrow across all DLC files in this group
    all_phases_rad = np.deg2rad(subset["mean_phase_deg"].values % 360)
    mean_phi, R    = circular_mean(all_phases_rad)

    ax.annotate("", xytext=(0.0, 0.0), xy=(mean_phi, R * 1.05),
                arrowprops=dict(color=group_color, lw=3, width=0.75, fill=True),
                zorder=5)

    mean_deg = float(np.degrees(mean_phi) % 360)
    legend_handles.append(
        plt.Line2D([0], [0], color=group_color, linewidth=2.5,
                   label=f"Grand mean  {mean_deg:.1f}°  (R={R:.3f})")
    )

    theta_ring = np.linspace(0, 2 * np.pi, 360)
    ax.plot(theta_ring, np.ones_like(theta_ring), color="lightgray",
            linewidth=0.8, zorder=1)

    ax.set_ylim(0, 1.1)
    ax.set_yticks([])
    ax.set_title(f"{genotype}  —  {p_id}\n"
                 f"n = {len(subset)} DLC files  ({len(mice)} mice)",
                 pad=20, fontsize=25)
    ax.legend(handles=legend_handles, loc="center left",
              bbox_to_anchor=(1.25, 0.5), frameon=False, fontsize=20)
    plt.tight_layout()
   
    out_name_png = f"polar_{genotype}_{p_id}.png"
    out_name_svg = f"polar_{genotype}_{p_id}.svg"

    if save_as_svg == 1:
        
        full_path = os.path.join(SAVE_PATH, "svg_output", out_name_svg)


        plt.savefig(full_path, format='svg', bbox_inches="tight", transparent=True)
        print(f"Saved: {out_name_svg} as SVG")

    elif save_as_svg == 0:
        full_path = os.path.join(SAVE_PATH, "png_output", out_name_png)
  
        plt.savefig(full_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_name_png} as PNG")

    plt.close()
    plt.show()
    

def print_summary_table(results_df):
    """
    Prints a clean summary table of mean ± std inter-phase
    for specified genotype × timepoint combinations.
    """
    SUMMARY_GROUPS = [
        ("WT",   "p49"),
        ("SOD1", "p49"),
        ("SOD1", "p63"),
        ("SOD1", "p112"),
    ]

    print("\n" + "=" * 65)
    print("INTER-PHASE SUMMARY TABLE")
    print("=" * 65)
    print(f"  {'Group':<16} {'N mice':<9} {'N files':<9} {'Mean (°)':<12} {'SD (°)':<10} {'Circ. R'}")
    print(f"  {'-'*63}")

    for genotype, tp in SUMMARY_GROUPS:
        subset = results_df[
            (results_df["genotype"] == genotype) &
            (results_df["p_id"]    == tp)
        ]

        if subset.empty:
            print(f"  {genotype+' '+tp:<16} {'—':<9} {'—':<9} {'—':<12} {'—':<10} —")
            continue

        phases  = subset["mean_phase_deg"].dropna().values
        n_mice  = subset["mouse_number"].nunique()
        n_files = len(phases)

        mean_phase = np.mean(phases)
        std_phase  = np.std(phases, ddof=1) if len(phases) > 1 else 0.0

        # circular R for consistency with rest of pipeline
        theta    = np.deg2rad(phases)
        _, circ_R = circular_mean(theta)

        print(f"  {genotype+' '+tp:<16} {n_mice:<9} {n_files:<9} "
              f"{mean_phase:<12.2f} {std_phase:<10.2f} {circ_R:.3f}")

    print("=" * 65)


# =============================================================================
# Intra-trial polar plot — every per-stride phase as a dot
# =============================================================================
def plot_intra_trial(results_df, genotype, p_id, n_bins=36):
    """
    Intra-trial polar plot for one genotype × timepoint.

    Per-stride phases (pooled across all DLC files and mice) are displayed
    as a rose histogram (binned counts as wedges). One grand-mean arrow is
    overlaid across all strides.
    """
    subset = results_df[
        (results_df["genotype"] == genotype) &
        (results_df["p_id"]    == p_id)
    ].copy()

    if subset.empty:
        print(f"  No intra-trial data for {genotype} {p_id}, skipping.")
        return

    tp_list     = sorted(results_df["p_id"].unique(), key=extract_p_number)
    tp_idx      = tp_list.index(p_id) if p_id in tp_list else 0
    ref_colors  = ["goldenrod", "salmon", "mediumorchid", "deepskyblue"]
    group_color = ref_colors[tp_idx % len(ref_colors)]

    # ── collect all phases ────────────────────────────────────────────────────
    all_stride_phases = []
    for _, row in subset.iterrows():
        phases = row.get("per_stride_phases_rad", None)
        if phases is None:
            continue
        phases = np.asarray(phases)
        if phases.size == 0:
            continue
        all_stride_phases.append(phases)

    if not all_stride_phases:
        print(f"  No per-stride phases available for {genotype} {p_id}.")
        return

    all_phases_cat = np.concatenate(all_stride_phases)
    n_mice         = subset["mouse_number"].nunique()
    n_total        = len(all_phases_cat)

    # ── rose histogram ────────────────────────────────────────────────────────
    bin_edges   = np.linspace(0, 2 * np.pi, n_bins + 1)
    bin_width   = bin_edges[1] - bin_edges[0]
    counts, _   = np.histogram(all_phases_cat, bins=bin_edges)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = plt.figure(figsize=(16, 12))
    ax  = fig.add_subplot(111, projection="polar")
    ax.spines['polar'].set_visible(False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.grid(linewidth=1.2)
    ax.tick_params(axis='x', labelsize=18)

    ax.bar(
        bin_centers,
        counts,
        width=bin_width,
        bottom=0,
        color=group_color,
        alpha=0.75,
        edgecolor="white",
        linewidth=0.6,
        zorder=2,
    )

    # Radial ticks showing raw counts
    max_count  = counts.max() if counts.max() > 0 else 1
    tick_fracs = np.array([0.25, 0.50, 0.75, 1.0])
    tick_vals  = (tick_fracs * max_count).astype(int)
    ax.set_yticks(tick_vals)
    ax.set_yticklabels([str(v) for v in tick_vals], fontsize=11, color="grey")

    # grand-mean arrow 
    mean_phi, R = circular_mean(all_phases_cat)
    arrow_len   = max_count * R  # scale into count space

    ax.annotate("", xytext=(0.0, 0.0), xy=(mean_phi, arrow_len),
                arrowprops=dict(color="black", lw=3, width=0.75, fill=True),
                zorder=5)

    mean_deg = float(np.degrees(mean_phi) % 360)

    # legend
    legend_handles = [
        mpatches.Patch(facecolor=group_color, alpha=0.75, edgecolor="white",
                       label=f"Stride count  (n bins = {n_bins})"),
        plt.Line2D([0], [0], color="black", linewidth=2.5,
                   label=f"Grand mean  {mean_deg:.1f}°  (R={R:.3f})"),
    ]

    ax.legend(handles=legend_handles, loc="center left",
              bbox_to_anchor=(1.25, 0.5), frameon=False, fontsize=20)

    ax.set_title(f"{genotype}  —  {p_id}  [intra-trial: per-stride phases]\n"
                 f"n = {n_total} strides  ({n_mice} mice)",
                 pad=20, fontsize=25)

    plt.tight_layout()

    out_name_png = f"intra_trial_{genotype}_{p_id}.png"
    out_name_svg = f"intra_trial_{genotype}_{p_id}.svg"

    if save_as_svg == 1:
        
        full_path = os.path.join(SAVE_PATH,"svg_output",out_name_svg)
   

        plt.savefig(full_path, format='svg', bbox_inches="tight", transparent=True)
        print(f"Saved: {out_name_svg} as SVG")
    elif save_as_svg == 0:
        
        full_path = os.path.join(SAVE_PATH,"png_output",out_name_png)
       

        plt.savefig(full_path, dpi=150, bbox_inches="tight", transparent=True)
        print(f"Saved: {out_name_png} as PNG")

    plt.close()
    plt.show()


# Descriptive statistics
def print_descriptive_stats(results_df):
    
    print("\n" + "=" * 72)
    print("DESCRIPTIVE STATISTICS — Mean Phase by Genotype × Timepoint")
    print("=" * 72)

    timepoints = sorted(results_df["p_id"].unique(), key=extract_p_number)

    for genotype in GENOTYPE_ORDER:
        gdf = results_df[results_df["genotype"] == genotype]
        if gdf.empty:
            continue

        print(f"\n── {genotype} ──")
        print(f"  {'Timepoint':<10} {'N files':<9} {'N mice':<8} "
              f"{'Circ. mean':<13} {'Circ. SD':<11} {'Mean R':<9} {'SD R'}")
        print(f"  {'-'*72}")

        for tp in timepoints:
            tdf = gdf[gdf["p_id"] == tp]
            if tdf.empty:
                continue

            phases = tdf["mean_phase_deg"].dropna().values
            rs     = tdf["vector_strength"].dropna().values
            n_mice = tdf["mouse_number"].nunique()

            if len(phases) > 0:
                theta = np.deg2rad(phases)
                circ_mean_val, R_mean_vec = circular_mean(theta)
                circ_mean_deg = float(np.degrees(circ_mean_val) % 360)
                circ_sd = float(np.degrees(np.sqrt(-2 * np.log(R_mean_vec + 1e-9))))
            else:
                circ_mean_deg = circ_sd = np.nan

            print(f"  {tp:<10} {len(phases):<9} {n_mice:<8} "
                  f"{circ_mean_deg:<13.2f} {circ_sd:<11.2f} "
                  f"{rs.mean():<9.3f} {rs.std():.3f}")

# Main
def main():
    # 1. Find and group files
    triplets = find_and_group_h5(ROOT_PATH)

    # 2. Calculate phase for every individual DLC file
    all_results = []

    sorted_keys = sorted(
        triplets.keys(),
        key=lambda k: (extract_p_number(k[0] + "_"), k[1])
    )

    for (p_id, mouse_num) in sorted_keys:
        entries  = triplets[(p_id, mouse_num)]
        genotype = entries[0]["genotype"]
        print(f"\n{'─'*55}")
        print(f"Trial: {p_id} | Mouse {mouse_num} | {genotype} "
              f"| {len(entries)} DLC file(s)")

        for entry in sorted(entries, key=lambda e: e["dlc_num"]):
            result = calculate_phase_from_file(entry)
            if result is None:
                continue

            all_results.append({
                "p_id":                  p_id,
                "p_num":                 extract_p_number(p_id + "_"),
                "mouse_number":          mouse_num,
                "genotype":              genotype,
                "dlc_num":               entry["dlc_num"],
                "mean_phase_deg":        result["mean_phase_deg"],
                "vector_strength":       result["vector_strength"],
                "n_strides":             result["n_strides"],
                # per-stride phases in radians — used by plot_intra_trial
                "per_stride_phases_rad": result["per_stride_phases"],
                "n_auto_peaks":          result["n_auto_peaks"],
                "n_missed":              result["n_missed"],
                "n_total":               result["n_total"],
                "perc_missed":           result["perc_missed"],
            })

    if not all_results:
        print("No results — check your ROOT_PATH and file naming.")
        return

    results_df = pd.DataFrame(all_results)

    # 3. Descriptive statistics
    print_descriptive_stats(results_df)
    print_summary_table(results_df)  

    # 4. One polar plot + one intra-trial plot per genotype × timepoint
    timepoints = sorted(results_df["p_id"].unique(), key=extract_p_number)
    for genotype in GENOTYPE_ORDER:
        for tp in timepoints:
            plot_polar_genotype_timepoint(results_df, genotype, tp)
            plot_intra_trial(results_df, genotype, tp)
    
    if save_csv == 1:
       
        os.makedirs(SAVE_PATH, exist_ok=True)

        csv_path = os.path.join(SAVE_PATH, "systemic_raw_data.csv")

        results_df.to_csv(csv_path, index=False)

        print(f"\n[CSV] Saved → {csv_path}")



if __name__ == "__main__":
    main()