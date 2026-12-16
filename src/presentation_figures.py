"""Vector figures for the Beamer talk. Read the report and presentation results."""
import json
import numpy as np
from . import plotstyle as style
import matplotlib.pyplot as plt


def pair():
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.14))
    fig.subplots_adjust(wspace=.33, left=.09, right=.985, bottom=.20, top=.965)
    for ax in axes:
        ax.tick_params(which="minor", length=1.4)
    return fig, axes


def curve(ax, x, y, i, label, **kwargs):
    ax.plot(x, y, label=label, **style.get_series_style(i), **kwargs)


def draw_start(tr, path):
    """Compare the same three schedules for two initial gaps, using paired draws."""
    with plt.rc_context({"font.family": "sans-serif", "mathtext.fontset": "dejavusans",
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.46))
        fig.subplots_adjust(left=.087, right=.979, top=.823, bottom=.18, wspace=.28)
        t = np.array(tr["updates"])
        keep = (t <= 5000) & (t % 20 == 0)
        start = t >= 1000
        for ax, case, limits in zip(axes, ("far", "near"), ((.009, 1.1e5), (.009, 2.2))):
            ax.axvline(1000, color=style.INK_MUTED, ls=":", lw=1)
            for i, (key, label) in enumerate([("fixed", "Fixed throughout"),
                                              ("direct", "Diminishing from the start"),
                                              ("warm", "Warm start (1,000 fixed steps)")]):
                # Up to update 1,000 the warm start follows the fixed path exactly.
                mask = (keep & start) if key == "warm" else keep
                values = np.array(tr[case][key])
                ax.plot(t[mask], values[mask], label=label, color=style.COLORS[i],
                        lw=[1, 1.25, 1.3][i], ls=["-", "--", "-"][i],
                        marker=["o", "s", "^"][i], markevery=25, markersize=4.2)
            ax.set(xlim=(0, 5000), ylim=limits, yscale="log",
                   xlabel="Total updates", ylabel="Mean gap")
            ax.set_xticks(np.arange(0, 5001, 1000))
            ax.tick_params(axis="both", which="major", pad=2)
        axes[0].set_yticks([1e-2, 1, 100, 10000])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   frameon=False, fontsize=8.5, handlelength=2.25, columnspacing=1.7)
        style.save_figure(fig, path)


def draw_decay(beta, sweep, path):
    fig, (a, b) = pair()
    a.plot(beta["k"], beta["20"], color="#863DA1", lw=1.35, marker="D",
           markersize=4.2, markeredgecolor="white", markeredgewidth=.5, markevery=18,
           label=r"$\beta c=20$")
    for i, bc in enumerate(["2", "0.2", "0.02"]):
        curve(a, beta["k"], beta[bc], i, rf"$\beta c={bc}$", markevery=18)
    a.set(xscale="log", yscale="log", xlabel="Iteration $k$", ylabel="Mean gap")
    a.legend(loc="lower left", fontsize=7.5, labelspacing=.27, borderpad=.25)
    b.axvline(1, ls=":", color=style.INK_MUTED)
    b.text(1.25, .024, r"$\beta c>1$", fontsize=8)
    curve(b, sweep["beta_times_c"], sweep["gap"], 0, "")
    b.set(xscale="log", yscale="log", xlabel=r"$\beta c$", ylabel="Late mean gap",
          ylim=(.00013,.05))
    b.annotate("0.5", (.5,min(sweep["gap"])), xytext=(.095,.00025),
               arrowprops=dict(arrowstyle="->", lw=.8), fontsize=8)
    style.save_figure(fig, path)


def draw_conditioning(rows, path):
    """Measured SG curves when c (left) or L (right) is changed alone."""
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 1.85), sharey=True)
    fig.subplots_adjust(wspace=.07, left=.09, right=.985, bottom=.225, top=.965)
    for ax, knob in zip(axes, ("c", "L")):
        for i, r in enumerate([r for r in rows if r["knob"] == knob]):
            label = f"$c={r['c']:g}$" if knob == "c" else f"$L={r['L']:.2f}$"
            curve(ax, r["k"], r["gaps"], i, label, markevery=22)
        ax.set(xscale="log", yscale="log", xlabel="Iteration $k$", xlim=(1, 4e5), ylim=(2e-6, 6))
        ax.set_yticks([1e-5, 1e-3, 1e-1])
        ax.legend(loc="lower left", ncol=2, columnspacing=.8, handlelength=1.6,
                  labelspacing=.2, borderpad=.3)
    axes[0].set_ylabel("Measured mean gap")
    style.save_figure(fig, path)


def draw(root):
    style.apply_style()
    plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans",
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "lines.markersize": 5})
    def read(name):
        return json.loads((root / "results" / (name+".json")).read_text(encoding="utf8"))
    def save(fig, name):
        style.save_figure(fig, root / "figures" / ("talk_"+name+".pdf"))

    report = read("numbers")
    data = read("presentation_sweeps")
    rows = read("presentation_cost")["rows"]
    assert len(rows) == 36
    tr = data["schedules"]
    draw_decay(tr["beta"], report["experiment6"]["beta_sweep"],
               root / "figures" / "talk_decay.pdf")

    draw_start(tr, root / "figures" / "talk_start.pdf")
    curves = root / "results" / "presentation_conditioning.json"
    if curves.exists():
        draw_conditioning(read("presentation_conditioning")["rows"],
                          root / "figures" / "talk_conditioning.pdf")

    fig, (a, b) = pair()
    f = report["experiment4"]
    sizes = np.array(f["batches_a"])
    a.loglog(sizes, f["floors_a"], **style.get_series_style(0), label="Measured floor")
    a.loglog(sizes, f["floors_a"][0]/sizes, ls="--", color=style.INK_MUTED,
             label=r"First floor divided by $b$")
    a.set(xlabel="Batch size $b$", ylabel="Mean floor")
    a.set_xticks(sizes, list(map(str,sizes)))
    a.legend(loc="upper right")
    for i, row in enumerate(data["batches"]):
        work = np.array(row["work"])
        keep = work>=512
        curve(b, work[keep], np.array(row["gaps"])[keep], i,
              r"$b="+str(row["batch"])+"$", markevery=10)
    b.set(xscale="log", yscale="log", xlabel="Sample gradients", ylabel="Mean gap",
          ylim=(.0018, 40))
    b.legend(loc="upper right", ncol=2)
    save(fig, "batch")

    fig, (a, b) = pair()
    for i, method in enumerate(["Full GD", "Simple SG", "Mini-batch SG"]):
        select = [r for r in rows if r["method"] == method and r["epsilon"]==.001]
        for ax, col in ((a,"gradients"),(b,"ms")):
            curve(ax, [r["n"] for r in select], [r[col] for r in select],
                  [1,0,2][i], ["Full GD", "Simple SG", "Batch of 64"][i])
    for ax, ylabel in [(a,"Sample gradients"), (b,"Time (ms)")]:
        ax.set(xscale="log", yscale="log", xlabel="Training samples $n$", ylabel=ylabel)
        ax.set_xticks([200,2000,20000,200000],["200","2,000","20,000","200,000"])
    a.legend(loc="upper left", labelspacing=.18)
    save(fig, "cost")
