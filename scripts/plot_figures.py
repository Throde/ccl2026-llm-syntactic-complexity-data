"""Redraw Figures 2–4 using the published plotting inputs."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
METRICS = ["mdd", "mhd", "mhdd", "mtdl", "mth", "mtw", "msl", "mv", "vk", "hi", "hf"]
LABELS = [metric.upper() for metric in METRICS]
COLS = [("English", "DeepSeek"), ("English", "Qwen"), ("Chinese", "DeepSeek"), ("Chinese", "Qwen")]


def save_figure(fig, output, filename):
    png = output / f"{filename}.png"
    pdf = output / f"{filename}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    with Image.open(png) as image:
        optimized = image.convert("RGB").quantize(
            colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE,
        )
        optimized.save(png, optimize=True, dpi=(600, 600))
    print(png)
    print(pdf)


def closed(values):
    return np.r_[values, values[0]]

def plot_radar(output):
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 15,
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": 0.8,
            "lines.antialiased": True,
            "patch.antialiased": True,
            "savefig.dpi": 600,
            "figure.dpi": 180,
        }
    )

    blue = "#4169D8"
    red = "#E64B4B"
    grid = "#C8C8C8"
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False)
    angles_closed = np.r_[angles, angles[0]]
    radar = pd.read_csv(TABLES / "figure_2_radar_values.csv")

    fig, axes = plt.subplots(
        1,
        2,
        subplot_kw={"projection": "polar"},
        figsize=(10.6, 5.15),
        dpi=180,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.045, right=0.955, top=0.82, bottom=0.08, wspace=0.28)

    for ax, language, panel in zip(axes, ["EN", "ZH"], ["(a) English", "(b) Chinese"]):
        selected = radar[radar["language"] == language]
        deepseek = selected[selected["model"] == "deepseek"].set_index("metric").loc[LABELS]
        qwen = selected[selected["model"] == "qwen"].set_index("metric").loc[LABELS]
        effects = deepseek["signed_rank_biserial"].to_numpy()
        if not np.array_equal(effects, qwen["signed_rank_biserial"].to_numpy()):
            raise ValueError(f"{language} effect sizes disagree across model records.")
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels([])
        ax.set_xticks(angles)
        ax.set_xticklabels(LABELS, fontweight="normal", fontsize=16)
        ax.tick_params(axis="x", pad=12)
        ax.grid(color=grid, linewidth=0.55, alpha=0.9)
        ax.spines["polar"].set_color(grid)
        ax.spines["polar"].set_linewidth(0.65)

        ds = closed(deepseek["profile_radius"].to_numpy())
        qw = closed(qwen["profile_radius"].to_numpy())

        # Draw fills separately with equal alpha. The overlap becomes visibly
        # blended instead of being dominated by the second polygon.
        ax.fill(angles_closed, ds, color=blue, alpha=0.13, zorder=2, linewidth=0)
        ax.fill(angles_closed, qw, color=red, alpha=0.13, zorder=2, linewidth=0)
        ax.plot(angles_closed, ds, color=blue, linewidth=1.9, solid_joinstyle="round", zorder=4)
        ax.plot(angles_closed, qw, color=red, linewidth=1.9, linestyle=(0, (4, 2)), solid_joinstyle="round", zorder=5)

        # One marker per metric gives the item-level effect size from Table 3.
        # Radius is |r_rb|; marker colour/face identifies the model with the
        # larger item mean. Points at |r_rb| = 1 sit on the outer ring.
        ds_higher = effects > 0
        qw_higher = effects < 0
        radii = np.abs(effects)
        ax.scatter(
            angles[ds_higher], radii[ds_higher],
            s=54, marker="o", facecolors=blue, edgecolors=blue,
            linewidths=1.0, zorder=8, clip_on=False,
        )
        ax.scatter(
            angles[qw_higher], radii[qw_higher],
            s=58, marker="o", facecolors="white", edgecolors=red,
            linewidths=1.6, zorder=8, clip_on=False,
        )

        ax.set_title(panel, y=1.16, fontsize=17, fontweight="normal")

    handles = [
        mpl.lines.Line2D(
            [], [], color=blue, linewidth=2.0, marker="o", markersize=6.6,
            markerfacecolor=blue, markeredgecolor=blue, label="DeepSeek",
        ),
        mpl.lines.Line2D(
            [], [], color=red, linewidth=2.0, linestyle=(0, (4, 2)),
            marker="o", markersize=6.9, markerfacecolor="white",
            markeredgecolor=red, markeredgewidth=1.4, label="Qwen",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        frameon=False,
        ncol=1,
        fontsize=15,
        handlelength=2.6,
        handletextpad=0.5,
    )

    save_figure(fig, output, "figure_2_syntactic_profiles")

def plot_msl_mdd(output):
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 12,
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": 0.7,
            "lines.antialiased": True,
            "patch.antialiased": True,
            "savefig.dpi": 600,
            "figure.dpi": 180,
            "axes.unicode_minus": False,
        }
    )

    blue = "#4169D8"
    red = "#E64B4B"
    grid = "#E6E6E6"
    spine = "#A8A8A8"
    inputs = pd.read_csv(TABLES / "figure_4_item_inputs.csv", dtype={"item_id": str})

    ranges = {
        "English": {
            "xlim": (7.2, 19.0), "ylim": (2.1, 3.65),
            "xticks": [8, 10, 12, 14, 16, 18],
            "yticks": [2.2, 2.5, 2.8, 3.1, 3.4],
        },
        "Chinese": {
            "xlim": (11.2, 29.5), "ylim": (2.6, 4.4),
            "xticks": [12, 16, 20, 24, 28],
            "yticks": [2.7, 3.0, 3.3, 3.6, 3.9, 4.2],
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.35), dpi=180)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.89, wspace=0.25)

    for ax, language, panel in zip(axes, ("English", "Chinese"), ("(a) English", "(b) Chinese")):
        cfg = ranges[language]
        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(*cfg["ylim"])
        ax.set_xticks(cfg["xticks"])
        ax.set_yticks(cfg["yticks"])
        ax.grid(True, color=grid, linewidth=0.55, zorder=0)
        for border in ax.spines.values():
            border.set_color(spine)
            border.set_linewidth(0.75)
        ax.tick_params(axis="both", labelsize=11, colors="#444444", length=0)

        for model, color, marker, line_style in (
            ("DeepSeek", blue, "o", "-"),
            ("Qwen", red, "o", (0, (4, 2))),
        ):
            code = {"English": "EN", "Chinese": "ZH"}[language]
            items = inputs[(inputs["language"] == code) & (inputs["model"] == model.lower())]
            x = items["msl"].to_numpy(float)
            y = items["mdd"].to_numpy(float)
            if not (np.all((x >= cfg["xlim"][0]) & (x <= cfg["xlim"][1]))
                    and np.all((y >= cfg["ylim"][0]) & (y <= cfg["ylim"][1]))):
                raise ValueError(f"Axis limits would hide item-level points for {language} {model}")

            if model == "DeepSeek":
                ax.scatter(x, y, s=19, marker=marker, color=color,
                           alpha=0.52, linewidths=0, zorder=2)
            else:
                ax.scatter(x, y, s=28, marker=marker, facecolors="none",
                           edgecolors=color, linewidths=1.0, alpha=0.66, zorder=3)

            slope, intercept = np.polyfit(x, y, 1)
            x_fit = np.linspace(*cfg["xlim"], 200)
            ax.plot(x_fit, slope * x_fit + intercept, color=color,
                    linewidth=1.8, linestyle=line_style, zorder=4)

        ax.set_xlabel("Mean Sentence Length (MSL)", fontsize=13, labelpad=9)
        ax.set_ylabel("Mean Dependency Distance (MDD)", fontsize=13, labelpad=9)
        ax.set_title(panel, fontsize=16, fontweight="normal", pad=9)

    handles = [
        Line2D([], [], color=blue, marker="o", markersize=5, linewidth=1.8,
               label="DeepSeek", markerfacecolor=blue, markeredgewidth=0),
        Line2D([], [], color=red, marker="o", markersize=6, linewidth=1.8,
               linestyle=(0, (4, 2)), label="Qwen", markerfacecolor="none",
               markeredgewidth=1.0),
    ]
    for ax in axes:
        ax.legend(handles=handles, loc="upper left", frameon=True,
                  facecolor="white", framealpha=0.8, edgecolor="none",
                  fontsize=12.5, handlelength=2.8)

    save_figure(fig, output, "figure_3_msl_mdd")

def load_matrix(df: pd.DataFrame, panel: str) -> tuple[np.ndarray, np.ndarray]:
    selected = df[(df["panel"] == panel) & (df["unit"] == "item")].copy()
    if len(selected) != len(METRICS) * len(COLS) or not (selected["n"] == 300).all():
        raise ValueError(f"Expected 44 item-level correlations with n=300 for {panel}")
    if selected[["language", "model", "metric"]].duplicated().any():
        raise ValueError(f"Duplicate item-level correlations for {panel}")
    if not (selected["significant_fdr"] == (selected["q_fdr"] < 0.05)).all():
        raise ValueError(f"FDR significance flags disagree with q-values for {panel}")
    vals = np.zeros((len(METRICS), len(COLS)))
    sig = np.zeros_like(vals, dtype=bool)
    for i, metric in enumerate(METRICS):
        for j, (lang, model) in enumerate(COLS):
            row = selected[
                (selected["language"] == {"English": "EN", "Chinese": "ZH"}[lang])
                & (selected["model"] == model.lower())
                & (selected["metric"] == metric.upper())
            ]
            if len(row) != 1:
                raise ValueError(f"Missing {panel} correlation for {lang} {model} {metric}")
            vals[i, j] = float(row["r"].iloc[0])
            sig[i, j] = bool(row["significant_fdr"].iloc[0])
    if not np.isfinite(vals).all() or (np.abs(vals) > 1).any():
        raise ValueError(f"Invalid correlation coefficient in {panel}")
    return vals, sig


def draw_panel(ax, vals: np.ndarray, sig: np.ndarray, title: str) -> None:
    cmap = LinearSegmentedColormap.from_list("soft_rb", ["#4A73C9", "#F2F2F2", "#E65A5A"], N=256)
    norm = Normalize(vmin=-0.32, vmax=0.32)

    ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(len(METRICS) - 0.5, -1.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(len(METRICS)):
        for j in range(4):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#E7E7E7", linewidth=0.9))
            value = vals[i, j]
            txt = ("0.000" if abs(value) < 0.0005 else f"{value:+.3f}") + ("*" if sig[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=12.2,
                    color="white" if value <= -0.23 else "black")

    # Language headers and thin grouping lines.
    ax.text(0.5, -1.43, "English", ha="center", va="center", fontsize=14,
            fontweight="normal")
    ax.text(2.5, -1.43, "Chinese", ha="center", va="center", fontsize=14,
            fontweight="normal")
    ax.plot([-0.45, 1.45], [-1.12, -1.12], color="#333333", linewidth=0.7, clip_on=False)
    ax.plot([1.55, 3.45], [-1.12, -1.12], color="#333333", linewidth=0.7, clip_on=False)

    for j, model in enumerate(["DeepSeek", "Qwen", "DeepSeek", "Qwen"]):
        ax.text(j, -0.46, model, ha="center", va="bottom", fontsize=13.4,
                fontweight="normal")

    ax.set_title(title, fontsize=18, fontweight="normal", pad=16)

def plot_heatmap(output):
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 12,
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "savefig.dpi": 600,
            "figure.dpi": 180,
            "axes.unicode_minus": False,
        }
    )

    results = pd.read_csv(TABLES / "figure_4_correlations.csv")
    acc, acc_sig = load_matrix(results, "accuracy")
    cons, cons_sig = load_matrix(results, "consistency")

    fig = plt.figure(figsize=(10.6, 5.35), dpi=180)
    gs = fig.add_gridspec(
        1,
        4,
        width_ratios=[1, 0.16, 1, 0.055],
        left=0.045,
        right=0.965,
        bottom=0.12,
        top=0.86,
        wspace=0.06,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    metric_ax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[0, 3])

    metric_ax.set_xlim(0, 1)
    metric_ax.set_ylim(len(METRICS) - 0.5, -1.9)
    metric_ax.axis("off")
    for row, label in enumerate(LABELS):
        metric_ax.text(0.5, row, label, ha="center", va="center",
                       fontsize=13, fontweight="normal")

    draw_panel(ax1, acc, acc_sig, "(a) Accuracy")
    draw_panel(ax2, cons, cons_sig, "(b) Consistency")

    cmap = LinearSegmentedColormap.from_list("soft_rb", ["#4A73C9", "#F2F2F2", "#E65A5A"], N=256)
    norm = Normalize(vmin=-0.32, vmax=0.32)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks([-0.32, -0.16, 0, 0.16, 0.32])
    cb.set_ticklabels(["-0.32", "-0.16", "0", "0.16", "0.32"])
    cb.ax.tick_params(labelsize=12, width=0.6)
    cb.outline.set_linewidth(0.5)
    cax.set_title("r", fontsize=13, pad=8)

    save_figure(fig, output, "figure_4_accuracy_consistency")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "figures")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plot_radar(output)
    plot_msl_mdd(output)
    plot_heatmap(output)


if __name__ == "__main__":
    main()
