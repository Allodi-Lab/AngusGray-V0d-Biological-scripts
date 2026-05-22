import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ptitprince as pt
import os 

# =========================================================
# FILE PATHS
# =========================================================
wt_missed_cycles_csv  = r"/mnt/d/Users/ag399/Dissertation/Kinematic_DLC_scripts/Systemic_Output/raw_wt_p45.csv"
sod1_missed_cycles_csv = r"/mnt/d/Users/ag399/Dissertation/Kinematic_DLC_scripts/Systemic_Output/sod1_raw.csv"
SAVE_PATH = r"/mnt/d/Users/ag399/Dissertation/Kinematic_DLC_scripts/Systemic_Output"

save_as_svg = 1

# =========================================================
# LOAD DATA
# =========================================================
wt_df   = pd.read_csv(wt_missed_cycles_csv)
sod1_df = pd.read_csv(sod1_missed_cycles_csv)

combined_df = pd.concat([wt_df, sod1_df], ignore_index=True)

# =========================================================
# CLEANING
# =========================================================
combined_df.columns = combined_df.columns.str.strip()

combined_df['p_num'] = pd.to_numeric(combined_df['p_num'], errors='coerce')
combined_df['perc_missed'] = pd.to_numeric(combined_df['perc_missed'], errors='coerce')

# =========================================================
# FILTER AGES
# =========================================================
ages_to_keep = [45, 63, 112]
combined_df  = combined_df[combined_df['p_num'].isin(ages_to_keep)]

# =========================================================
# CUSTOM GROUPS
# =========================================================
combined_df['group'] = np.where(
    combined_df['genotype'] == 'WT',
    'WT',
    'SOD1_P' + combined_df['p_num'].astype(int).astype(str)
)

order = ['WT', 'SOD1_P45', 'SOD1_P63', 'SOD1_P112']
order = [g for g in order if g in combined_df['group'].unique()]

# =========================================================
# FIGURE — A4 portrait, matched to plot_collective_summary
# =========================================================
sns.set_style("whitegrid")

fig = plt.figure(figsize=(10, 6))
gs  = fig.add_gridspec(
    1, 1,
    top=0.93, bottom=0.10,
    left=0.11, right=0.97,
)
ax = fig.add_subplot(gs[0, 0])

# =========================================================
# RAINCLOUD PLOT
# =========================================================
pt.RainCloud(
    x='group',
    y='perc_missed',
    data=combined_df,
    order=order,
    palette='Set2',
    bw=0.2,
    width_viol=0.6,
    width_box=0.25,
    orient='v',
    move=0.2,
    alpha=0.65,
    dodge=False,
    point_size=4,
    ax=ax,
)

# =========================================================
# LABELS
# =========================================================
ax.set_title('% Missed Cycles Across Groups', fontsize=13, fontweight='bold', pad=10)
ax.set_xlabel('Group',           fontsize=12)
ax.set_ylabel('% Missed Cycles', fontsize=12)
ax.tick_params(axis='x', rotation=15, labelsize=11)
ax.tick_params(axis='y', labelsize=11)

# =========================================================
# MEAN ± SEM
# =========================================================
summary_df = (
    combined_df
    .groupby('group')['perc_missed']
    .agg(
        mean='mean',
        sd='std',
        sem='sem',
        n='count'
    )
    .reset_index()
)

print("\n=== Missed Cycles Summary ===")
print(summary_df.round(3))

for _, row in summary_df.iterrows():
    if row['group'] in order:
        xpos = order.index(row['group'])
        ax.errorbar(
            xpos, row['mean'], yerr=row['sem'],
            fmt='o', color='black',
            capsize=5, markersize=8, zorder=10,
        )

# =========================================================
# SAVE — matched to plot_collective_summary save logic
# =========================================================
if save_as_svg == 1:
    out_dir = os.path.join(SAVE_PATH, "svg_output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "raincloud_missed_cycles.svg")
    plt.savefig(out_path, format='svg', bbox_inches='tight', transparent=True)
    plt.close()
    print(f"[SAVED] {out_path}")
else:
    out_dir = os.path.join(SAVE_PATH, "png_output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "raincloud_percent_missed_cycles.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")