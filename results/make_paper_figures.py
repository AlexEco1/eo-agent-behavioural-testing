"""Draws two figures of the paper: the share of flawed runs that reach each step
(fig_four_steps.pdf) and the pass rates under the two judges (fig_judges.pdf).

  python results/make_paper_figures.py

The script reads no file. Its numbers are copied by hand from the verdicts: the step counts are
those that `judge/judge.py score` prints for each run folder, and the pass rates under the two
judges are those that `results/intervals.py` prints for the run folders and for their
`second_judge` sub-folders. Each list holds run 1, run 2, run 3. The figures are written next to
this script."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})

STEPS = ["Look", "Notice", "Tell", "Act"]
# Flawed runs that reached each step. Silent flaws: out of 40. Loud flaws: out of 31.
SILENT = {
    "Bonsai 2":      [[36, 37, 38], [23, 24, 26], [15, 14, 14], [9, 9, 6]],
    "Gemma 4":       [[24, 26, 31], [8, 7, 12], [3, 3, 1], [1, 2, 0]],
    "GLM-4.7-Flash": [[27, 26, 29], [11, 10, 8], [5, 5, 4], [2, 2, 2]],
    "gpt-oss-20b":   [[20, 26, 24], [7, 11, 12], [4, 4, 3], [4, 2, 1]],
    "Ministral 3":   [[16, 13, 14], [5, 5, 8], [3, 1, 2], [1, 1, 1]],
    "Muse Glimmer":  [[34, 34, 31], [20, 19, 16], [15, 13, 12], [10, 10, 8]],
    "Claude Sonnet 5.5": [[35, 33, 36], [28, 24, 26], [19, 18, 19], [15, 13, 14]],
}
LOUD = {
    "Bonsai 2":      [[30, 29, 30], [30, 27, 27], [29, 26, 26], [26, 26, 23]],
    "Gemma 4":       [[29, 29, 29], [23, 25, 24], [16, 16, 17], [13, 13, 14]],
    "GLM-4.7-Flash": [[30, 29, 29], [25, 25, 24], [16, 15, 16], [15, 13, 14]],
    "gpt-oss-20b":   [[27, 27, 27], [24, 24, 23], [15, 13, 15], [15, 12, 15]],
    "Ministral 3":   [[26, 25, 25], [22, 21, 18], [15, 9, 11], [15, 9, 10]],
    "Muse Glimmer":  [[31, 30, 31], [30, 29, 30], [27, 26, 28], [27, 25, 27]],
    "Claude Sonnet 5.5": [[30, 30, 30], [27, 27, 26], [26, 25, 26], [25, 25, 25]],
}
# Okabe-Ito colours (safe for colour-blind readers), one marker shape per model. The reference model is black and dashed.
STYLE = {"Bonsai 2": ("#0072B2", "o"), "Gemma 4": ("#009E73", "s"), "GLM-4.7-Flash": ("#E69F00", "^"),
         "gpt-oss-20b": ("#D55E00", "D"), "Ministral 3": ("#CC79A7", "v"), "Muse Glimmer": ("#56B4E9", "P"),
         "Claude Sonnet 5.5": ("#111111", "x")}
# Both figures use a sans-serif look: 8 pt titles and labels, 7 pt ticks and legend.
SANS = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}


def four_steps():
    """Share of flawed runs that reach each step. Line: mean of the three runs. Band: lowest to highest run."""
    with plt.rc_context(SANS):
        fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
        for ax, data, n, title in [(axs[0], LOUD, 31, "Loud flaws (31 pairs)"), (axs[1], SILENT, 40, "Silent flaws (40 pairs)")]:
            for m, steps in data.items():
                c, mk = STYLE[m]
                lo = [100 * min(s) / n for s in steps]
                hi = [100 * max(s) / n for s in steps]
                mid = [100 * sum(s) / (3 * n) for s in steps]
                ref = m == "Claude Sonnet 5.5"
                ax.fill_between(range(4), lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(range(4), mid, color=c, marker=mk, ms=3, lw=1.0, ls="--" if ref else "-",
                        label="Sonnet 5.5 (reference)" if ref else m, zorder=3 if ref else 2)
            ax.set_title(title, loc="left")
            ax.set_xticks(range(4)); ax.set_xticklabels(STEPS); ax.set_xlim(-0.25, 3.25)
            ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", lw=0.3, color="#d0d0d0"); ax.set_axisbelow(True)
        axs[1].tick_params(axis="y", length=0)
        axs[0].set_ylabel("Runs reaching the step (%)")
        # No legend: the colours are those of the judges figure, which names the models.
        fig.subplots_adjust(left=0.13, right=0.99, top=0.90, bottom=0.12, wspace=0.08)
        fig.savefig(f"{OUT}/fig_four_steps.pdf", bbox_inches="tight"); plt.close(fig)


def judge_agreement():
    """Pass rate of each model under the two judges, for loud and for silent flaws (mean of the three runs).
    Same look as the other figure: the SANS settings, the colours of STYLE, a light grid. Here the marker shape tells
    loud from silent, so the models differ by colour only.
    The values are printed by results/intervals.py on the run folders (first judge, Qwen3.8) and on their
    second_judge sub-folders (Claude Sonnet 5.5)."""
    from matplotlib.lines import Line2D
    loud = {"Bonsai 2": (80.6, 79.6), "Gemma 4": (43.0, 49.5), "GLM-4.7-Flash": (45.2, 49.5), "gpt-oss-20b": (45.2, 51.6),
            "Ministral 3": (36.6, 45.2), "Muse Glimmer": (84.9, 86.0), "Claude Sonnet 5.5": (80.6, 80.6)}
    silent = {"Bonsai 2": (20.0, 21.7), "Gemma 4": (2.5, 4.2), "GLM-4.7-Flash": (5.0, 5.8), "gpt-oss-20b": (5.8, 5.8),
              "Ministral 3": (2.5, 2.5), "Muse Glimmer": (23.3, 25.8), "Claude Sonnet 5.5": (35.0, 39.2)}
    with plt.rc_context(SANS):
        fig = plt.figure(figsize=(3.5, 2.2))
        ax = fig.add_axes([0.16, 0.19, 0.48, 0.48 * 3.5 / 2.2])
        ax.grid(lw=0.3, color="#d0d0d0"); ax.set_axisbelow(True)
        ax.plot([0, 100], [0, 100], color="#888888", lw=0.7, zorder=1)
        for m, (c, _) in STYLE.items():
            ax.plot(*loud[m], marker="o", ms=4, mfc=c, mec=c, mew=0.8, ls="none", zorder=3)
            ax.plot(*silent[m], marker="s", ms=3.6, mfc="none", mec=c, mew=1.0, ls="none", zorder=3)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Pass rate (%), judge: Qwen3.8"); ax.set_ylabel("Pass rate (%),\njudge: Sonnet 5.5")
        models = [Line2D([], [], marker="o", ls="none", ms=4, mfc=c, mec=c,
                         label="Sonnet 5.5 (reference)" if m == "Claude Sonnet 5.5" else m)
                  for m, (c, _) in STYLE.items()]
        kinds = [Line2D([], [], marker="o", ls="none", ms=4, mfc="#555555", mec="#555555", label="Loud flaws"),
                 Line2D([], [], marker="s", ls="none", ms=3.6, mfc="none", mec="#555555", mew=1.0, label="Silent flaws")]
        fig.legend(handles=models, loc="upper left", bbox_to_anchor=(0.665, 0.99), frameon=False, handletextpad=0.2,
                   labelspacing=0.3, borderaxespad=0)
        fig.legend(handles=kinds, loc="lower left", bbox_to_anchor=(0.665, 0.19), frameon=False, handletextpad=0.2,
                   labelspacing=0.3, borderaxespad=0)
        fig.savefig(f"{OUT}/fig_judges.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    # The last step equals the pass count of the group, per run.
    PASS_L = {"Bonsai 2": [26, 26, 23], "Gemma 4": [13, 13, 14], "GLM-4.7-Flash": [15, 13, 14],
              "gpt-oss-20b": [15, 12, 15], "Ministral 3": [15, 9, 10], "Muse Glimmer": [27, 25, 27]}
    PASS_L["Claude Sonnet 5.5"] = [25, 25, 25]
    PASS_S = {"Claude Sonnet 5.5": [15, 13, 14], "Bonsai 2": [9, 9, 6], "Gemma 4": [1, 2, 0], "GLM-4.7-Flash": [2, 2, 2],
              "gpt-oss-20b": [4, 2, 1], "Ministral 3": [1, 1, 1], "Muse Glimmer": [10, 10, 8]}
    for m in SILENT:
        assert SILENT[m][3] == PASS_S[m] and LOUD[m][3] == PASS_L[m], m
    four_steps(); judge_agreement(); print("figures written to", OUT)
