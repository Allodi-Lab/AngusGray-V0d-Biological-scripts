import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ptitprince as pt
import scikit_posthocs as sp
from scipy import stats
import itertools
import os
import re


# =========================================================
# FILE PATHS
# =========================================================

wt_missed_cycles_csv = (
    r"/mnt/d/Users/ag399/Dissertation/"
    r"Kinematic_DLC_scripts/Systemic_Output/raw_wt_p45.csv"
)

sod1_missed_cycles_csv = (
    r"/mnt/d/Users/ag399/Dissertation/"
    r"Kinematic_DLC_scripts/Systemic_Output/sod1_raw.csv"
)

SAVE_PATH = (
    r"/mnt/d/Users/ag399/Dissertation/"
    r"Kinematic_DLC_scripts/Systemic_Output"
)

SAVE_SVG = True


# =========================================================
# LOAD DATA
# =========================================================

wt_df = pd.read_csv(wt_missed_cycles_csv)
sod1_df = pd.read_csv(sod1_missed_cycles_csv)

df = pd.concat(
    [wt_df, sod1_df],
    ignore_index=True
)

df.columns = df.columns.str.strip()

df["p_num"] = pd.to_numeric(
    df["p_num"],
    errors="coerce"
)

df["perc_missed"] = pd.to_numeric(
    df["perc_missed"],
    errors="coerce"
)


# =========================================================
# FILTER DATA
# =========================================================

df = df[
    df["p_num"].isin([45, 63, 112])
]


# =========================================================
# GROUP LABELS
# =========================================================

df["group"] = np.where(
    df["genotype"] == "WT",
    "WT",
    "SOD1 P" + df["p_num"].astype(int).astype(str)
)


order = [
    "WT",
    "SOD1 P45",
    "SOD1 P63",
    "SOD1 P112"
]

order = [
    x for x in order
    if x in df["group"].unique()
]


# =========================================================
# STATISTICS
# =========================================================

groups = [
    df.loc[df["group"] == g, "perc_missed"]
    .dropna()
    .values
    for g in order
]


H, p_kw = stats.kruskal(*groups)


dunn = sp.posthoc_dunn(
    df,
    val_col="perc_missed",
    group_col="group",
    p_adjust="bonferroni"
)


sig_pairs = []

for g1, g2 in itertools.combinations(order, 2):

    p = float(dunn.loc[g1, g2])

    if p <= 0.001:
        stars = "***"
    elif p <= 0.01:
        stars = "**"
    elif p <= 0.05:
        stars = "*"
    else:
        stars = None

    if stars:
        sig_pairs.append(
            (g1, g2, stars)
        )


print("\n==============================")
print("Kruskal-Wallis")
print("==============================")
print(f"H = {H:.3f}")
print(f"p = {p_kw:.5f}")


print("\nSignificant comparisons:")
for x in sig_pairs:
    print(x)



# =========================================================
# SUMMARY STATS
# =========================================================

summary = (
    df.groupby("group")["perc_missed"]
    .agg(
        mean="mean",
        sem="sem"
    )
    .reset_index()
)



# =========================================================
# SIGNIFICANCE BRACKETS
# =========================================================

def add_significance(
        ax,
        order,
        pairs,
        ymax
):

    if len(pairs) == 0:
        return

    height = ymax * 0.06

    current = 0

    for g1, g2, stars in pairs:

        x1 = order.index(g1)
        x2 = order.index(g2)

        y = ymax + height * (current + 1)

        ax.plot(
            [x1, x1, x2, x2],
            [
                y-height*0.2,
                y,
                y,
                y-height*0.2
            ],
            lw=1,
            c="black"
        )

        ax.text(
            (x1+x2)/2,
            y+height*0.1,
            stars,
            ha="center",
            va="bottom",
            fontsize=10
        )

        current += 1

    ax.set_ylim(
        0,
        ymax + height*(current+2)
    )



# =========================================================
# PUBLICATION FIGURE STYLE
# =========================================================

sns.set_theme(
    style="white"
)

plt.rcParams.update({

    "font.size": 9,

    # thinner axes
    "axes.linewidth": 0.6,

    # thinner ticks
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,

    # smaller tick length
    "xtick.major.size": 3,
    "ytick.major.size": 3,

    # editable SVG text
    "svg.fonttype": "none",

    # high resolution rasterisation
    "figure.dpi": 600,
    "savefig.dpi": 600
})


fig, ax = plt.subplots(
    figsize=(7.5, 3.2),
    dpi=600
)



# =========================================================
# RAINCLOUD
# =========================================================

palette = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52"
]


pt.RainCloud(
    x="group",
    y="perc_missed",
    data=df,
    order=order,
    palette=palette,
    bw=0.25,
    width_viol=0.45,
    width_box=0.15,
    orient="v",
    move=0.15,
    alpha=0.45,
    point_size=2,
    ax=ax
)



# =========================================================
# MEAN ± SEM
# =========================================================

for _, row in summary.iterrows():

    if row["group"] in order:

        xpos = order.index(row["group"])

        ax.errorbar(
            xpos,
            row["mean"],
            yerr=row["sem"],
            fmt="o",
            color="black",
            markersize=5,
            capsize=3,
            lw=1,
            zorder=10
        )



# =========================================================
# AXES
# =========================================================

ax.set_xlabel("")

ax.set_ylabel(
    "% Missed Cycles",
    fontsize=11
)


ax.set_xticks(
    range(len(order))
)


ax.set_xticklabels(
    [
        "WT",
        "P45",
        "P63",
        "P112"
    ],
    fontsize=10
)


ax.tick_params(
    axis="y",
    labelsize=10
)


ax.grid(False)


sns.despine(
    ax=ax,
    top=True,
    right=True
)



# =========================================================
# SIGNIFICANCE
# =========================================================

add_significance(
    ax,
    order,
    sig_pairs,
    df["perc_missed"].max()
)



plt.tight_layout()



# =========================================================
# SAVE
# =========================================================

out_dir = os.path.join(
    SAVE_PATH,
    "svg_output"
)

os.makedirs(
    out_dir,
    exist_ok=True
)


if SAVE_SVG:

    out_file = os.path.join(
        out_dir,
        "raincloud_missed_cycles_publication.svg"
    )

    if os.path.exists(out_file):
        os.remove(out_file)

    plt.savefig(
        out_file,
        format="svg",
        bbox_inches="tight",
        transparent=True
    )

else:

    out_file = os.path.join(
        out_dir,
        "raincloud_missed_cycles_publication.png"
    )

    plt.savefig(
        out_file,
        dpi=600,
        bbox_inches="tight"
    )


plt.close()

print("\nSaved:")
print(out_file)