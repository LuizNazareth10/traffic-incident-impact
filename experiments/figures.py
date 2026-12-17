"""Figures of the paper, from data/ and results/."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke
from sklearn.metrics import precision_recall_curve, roc_curve

from experiments.train import PREDICTIONS
from incident_impact.config import DATA, FIGURES, TABLES

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#d9d9d9"
WIDTH = 4.8

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": SOFT,
        "axes.linewidth": 0.6,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.labelcolor": INK,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)

CHOSEN = "XGBoost | message + sensors"
PERIOD = {"train": "training", "test": "test", "later": "later"}
NAMES = {
    "section_km": "section length", "hour": "hour of the day", "category": "type of incident",
    "largest_drop_pct": "largest speed drop", "delay_before_start_s": "delay before the start",
    "delay_max_10min_s": "largest delay, last 10 min", "normal_flow_vpm": "normal flow",
    "n_sensors": "number of sensors", "delay_now_s": "delay now",
    "normal_speed_kmh": "normal speed", "initial_loss_vh": "initial loss",
    "warning_age_s": "age of the warning", "detection_s": "time to detect",
    "delay_per_km": "delay per km", "trend_5min_s": "5-min trend",
    "publication_s": "time to publish", "reading_age_s": "age of the last reading",
    "sensors_reading": "sensors with data", "subtype": "subtype", "evidence": "evidence level",
    "peak": "peak hours", "weekend": "weekend", "carriageway": "carriageway",
}  # fmt: skip


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


CITIES = {
    "Amsterdam": (4.90, 52.37), "Rotterdam": (4.48, 51.92), "Utrecht": (5.12, 52.09), "Eindhoven": (5.47, 51.44),
    "Groningen": (6.57, 53.22), "Maastricht": (5.69, 50.85), "Arnhem": (5.91, 51.98),
}  # fmt: skip


def coverage_map():
    inc = pd.read_parquet(DATA / "incidents.parquet")
    lab = pd.read_parquet(DATA / "labels.parquet")
    sensors = pd.read_parquet(DATA / "sensors.parquet")
    inc = inc.merge(lab[["incident", "impact"]], on="incident")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    for ax, hit, title, color in [
        (axes[0], False, "without impact", BLUE),
        (axes[1], True, "with impact", ORANGE),
    ]:
        ax.scatter(sensors["lon"], sensors["lat"], s=0.2, color="#c4c4c4", rasterized=True)
        g = inc[inc["impact"] == hit]
        ax.scatter(g["lon"], g["lat"], s=2.6, color=color, alpha=0.6, linewidths=0, rasterized=True)
        for name, (x, y) in CITIES.items():
            left = name in ("Rotterdam", "Amsterdam")
            ax.annotate(name, (x, y), xytext=(-9 if left else 8, 5 if left else -7), textcoords="offset points",
                        ha="right" if left else "left", fontsize=5.8, color=INK,
                        path_effects=[withStroke(linewidth=1.6, foreground="white")])  # fmt: skip
        ax.set_title(f"{len(g):,} incidents {title}")
        ax.set_aspect(1 / np.cos(np.radians(52.2)))
        ax.set_xlim(3.75, 7.1)
        ax.set_ylim(50.7, 53.35)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02)
    save(fig, "map")


def calendar():
    t = pd.read_parquet(DATA / "features.parquet")
    d = t.groupby(["day", "split"])["impact"].agg(["size", "sum"]).reset_index()
    fig, ax = plt.subplots(figsize=(WIDTH, 1.45))
    colors = {"train": BLUE, "test": ORANGE, "later": AQUA}
    x = np.arange(len(d))
    ax.bar(x, d["size"], width=0.72, color=[colors[s] for s in d["split"]], alpha=0.35)
    ax.bar(x, d["sum"], width=0.72, color=[colors[s] for s in d["split"]])
    for i, r in enumerate(d.itertuples()):
        ax.text(i, r.size + 8, f"{r.sum}", ha="center", va="bottom", fontsize=6, color=SOFT)
    days = pd.to_datetime(d["day"])
    ax.set_xticks(x, [str(t.day) for t in days], fontsize=6.5)
    for _, g in days.groupby(days.dt.month):
        first, last = g.index[0], g.index[-1]
        ax.annotate(f"{g.iloc[0]:%b}", ((first + last) / 2, 0), xytext=(0, -17), ha="center", va="top",
                    xycoords=("data", "axes fraction"), textcoords="offset points", fontsize=6.5, color=SOFT)  # fmt: skip
    ax.set_ylabel("incidents")
    ax.grid(axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, ["training", "test", "later test"], ncols=3, loc="upper right",
              bbox_to_anchor=(1, 1.22))  # fmt: skip
    save(fig, "calendar")


def typical_accident(t):
    """The accident of the test period in the middle of a list of clear cases."""
    pick = t[(t["split"] == "test") & t["impact"] & (t["category"] == "accident")
             & (t["n_sensors"] >= 6) & t["total_vh"].between(20, 60)
             & t["warning_age_s"].between(40, 90)
             & (t["delay_max_10min_s"] < 15)].sort_values("total_vh")  # fmt: skip
    return pick.index[len(pick) // 2]


def example():
    """One incident as the pipeline sees it."""
    inc = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")
    t = pd.read_parquet(DATA / "features.parquet").set_index("incident")
    sections = pd.read_parquet(DATA / "corridors.parquet")
    speeds = pd.read_parquet(DATA / "speeds.parquet")
    delay = pd.read_parquet(DATA / "delay.parquet")
    name = typical_accident(t)
    r, s = inc.loc[name], sections[sections["incident"] == name]
    begin = r["t_start"].floor("min") - pd.Timedelta(minutes=30)
    end = min(r["t_until"], r["t_start"] + pd.Timedelta(minutes=75))
    v = speeds[speeds["site_id"].isin(s["site_id"]) & speeds["t_measured"].between(begin, end)]
    v = v.pivot_table(index="t_measured", columns="site_id", values="speed_kmh")
    v = v.reindex(pd.date_range(begin, end, freq="min"))[list(s["site_id"])]
    minute = (v.index - r["t_start"]).total_seconds() / 60

    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 2.15), sharex=True, height_ratios=[1, 1.25],
                               layout="constrained")  # fmt: skip
    image = a.pcolormesh(minute, np.arange(len(s)), v.T.to_numpy(), cmap="Blues", vmin=0, vmax=120,
                         shading="nearest", rasterized=True)  # fmt: skip
    a.set_yticks(np.arange(len(s)), [f"{-m / 1000:.1f} km" for m in s["along_m"]], fontsize=6)
    a.set_ylabel("distance before\nthe incident")
    fig.colorbar(image, ax=a, label="km/h", pad=0.01, aspect=12)
    d = delay[(delay["incident"] == name) & (delay["t"] <= end)]
    x = (d["t"] - r["t_start"]).dt.total_seconds() / 60
    b.plot(x, d["delay_s"], color=ORANGE)
    b.fill_between(x, 60, d["delay_s"], where=d["delay_s"] >= 60, color=ORANGE, alpha=0.25, lw=0)
    b.axhline(60, color=SOFT, lw=0.7, ls=(0, (4, 3)))
    b.text(x.min(), 63, "60 s", color=SOFT, fontsize=6.5, va="bottom")
    arrival = (r["t_arrival_local"] - r["t_start"]).total_seconds() / 60
    known = arrival - t.loc[name, "reading_age_s"] / 60
    for ax in (a, b):
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(arrival, color=BLUE, lw=1.1)
        ax.axvline(known, color=BLUE, lw=1.1, ls=(0, (2, 2)))
    for x0, text, side in [(known, "last reading we had", "right"), (arrival, "warning arrives", "left")]:
        a.annotate(text, (x0, 1), xytext=(-2 if side == "right" else 2, 3), ha=side, fontsize=6.5, color=SOFT,
                   xycoords=("data", "axes fraction"), textcoords="offset points")  # fmt: skip
    b.set_xlabel("minutes since the declared start")
    b.set_ylabel("delay (s)")
    b.set_ylim(0)
    save(fig, "example")
    return name


def clocks():
    t = pd.read_parquet(DATA / "features.parquet")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.52, 1.5))
    for column, color, x, label in [
        ("warning_age_s", BLUE, 1.2, "incident\nwarning"),
        ("reading_age_s", ORANGE, 3.7, "latest speed\nreading"),
    ]:
        v = np.sort(t[column].dropna().to_numpy()) / 60
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color)
        ax.text(x, 0.5, label, va="center", fontsize=7, bbox={"color": "white", "pad": 1})
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.set_xlabel("age when the warning arrives (minutes)")
    ax.set_ylabel("share of incidents")
    ax.grid()
    save(fig, "clocks")


def patterns():
    """Share of incidents with impact by type, hour and delay already on the road (training)."""
    t = pd.read_parquet(DATA / "features.parquet")
    t = t[t["split"] == "train"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.55), sharey=True, layout="constrained",
                             width_ratios=[1.3, 1, 1])  # fmt: skip
    by_type = t.groupby("category")["impact"].mean()
    axes[0].bar(range(3), by_type, color=BLUE, width=0.6)
    axes[0].set_xticks(range(3), ["accident", "obstruction", "stopped\nvehicle"], fontsize=6)
    hours = t.groupby((t["hour"] // 2).astype(int))["impact"].mean()
    axes[1].bar(hours.index * 2 + 1, hours, width=1.5, color=BLUE)
    axes[1].set_xticks([0, 6, 12, 18, 24])
    axes[1].set_xlabel("hour of the day")
    edges = [-1, 1, 5, 10, 20, 40, 1e9]
    g = t.groupby(pd.cut(t["delay_max_10min_s"].fillna(0), edges), observed=True)["impact"].mean()
    axes[2].bar(range(len(g)), g, color=BLUE, width=0.7)
    axes[2].set_xticks(range(len(g)), ["≤1", "5", "10", "20", "40", ">40"], fontsize=6)
    axes[2].set_xlabel("delay in the last 10 min (s)")
    axes[0].set_ylabel("share with impact")
    for ax in axes:
        ax.grid(axis="y")
    save(fig, "patterns")


ORDER = ["linear", "kNN", "tree", "forest", "XGBoost", "MLP", "deep MLP", "TabPFN"]


def feature_sets():
    c = pd.read_csv(TABLES / "classification.csv")
    sets = [("message", BLUE, "o"), ("message + sensors", ORANGE, "s"),
            ("message + sensors + physics", AQUA, "D")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.05), sharey=True, layout="constrained")
    for ax, period in zip(axes, ["test", "later"], strict=True):
        p = c[c["period"] == period].set_index(["model", "features"])["pr_auc"]
        for y, m in enumerate(ORDER[::-1]):
            v = [p[(m, s)] for s, _, _ in sets]
            ax.plot([min(v), max(v)], [y, y], color=GRID, lw=1.2, zorder=1)
            for (_, color, marker), x in zip(sets, v, strict=True):
                ax.scatter(x, y, s=20, color=color, marker=marker, edgecolor="white", lw=0.6, zorder=2)
        for name, text in [("group rate", "group rate"), ("delay rule", "delay rule")]:
            ax.axvline(p[(name, "none")], color=SOFT, lw=0.8, ls=(0, (4, 3)))
            ax.text(p[(name, "none")], len(ORDER) - 0.35, text, ha="center", fontsize=6, color=SOFT)
        ax.set_title(f"{PERIOD[period]} period", pad=12)
        ax.set_xlabel("PR-AUC")
        ax.grid(axis="x")
        ax.set_yticks(range(len(ORDER)), ORDER[::-1])
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
    handles = [plt.Line2D([], [], color=c_, marker=m, ls="", markersize=4.5) for _, c_, m in sets]
    fig.legend(handles, [s for s, _, _ in sets], loc="outside lower center", ncols=3)
    save(fig, "feature_sets")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), layout="constrained")
    c = pd.read_csv(TABLES / "classification.csv").set_index(["model", "features", "period"])
    for period, style in [("test", "-"), ("later", (0, (4, 2)))]:
        f = pd.read_parquet(PREDICTIONS / f"impact_{period}.parquet")
        y = f["impact"]
        for name, color, label in [(CHOSEN, BLUE, "XGBoost"), ("delay rule | none", AQUA, "delay rule"),
                                   ("group rate | none", ORANGE, "group rate")]:  # fmt: skip
            precision, recall, _ = precision_recall_curve(y, f[name])
            axes[0].plot(recall[:-1], precision[:-1], color=color, ls=style, lw=1.2,
                         label=f"{label}, {PERIOD[period]}")  # fmt: skip
            fpr, tpr, _ = roc_curve(y, f[name])
            axes[1].plot(fpr, tpr, color=color, ls=style, lw=1.2)
        s = c.loc[("XGBoost", "message + sensors", period)]
        axes[0].scatter(s["recall"], s["precision"], s=24, color=BLUE, edgecolor="white", zorder=3)
        fp = (1 - s["precision"]) / s["precision"] * s["recall"] * y.sum() / (~y).sum()
        axes[1].scatter(fp, s["recall"], s=24, color=BLUE, edgecolor="white", zorder=3)
    axes[0].set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].plot([0, 1], [0, 1], color=GRID, lw=0.8)
    axes[1].set(xlabel="false alarm rate", ylabel="recall", xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes:
        ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "curves")


def arrival():
    a = pd.read_csv(TABLES / "arrival.csv")
    names = ["joined by arrival", "joined by measurement, reported", "joined by measurement, in use"]
    text = ["joined by\narrival", "measurement\ntime, reported", "measurement\ntime, in use"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.5), sharey=True, layout="constrained")
    for ax, period in zip(axes, ["test", "later"], strict=True):
        v = a[a["period"] == period].set_index("features")["pr_auc"].reindex(names)
        ax.bar(range(3), v, color=[BLUE, "#f9c3a6", ORANGE], width=0.6)
        for i, x in enumerate(v):
            ax.text(i, x + 0.01, f"{x:.2f}", ha="center", color=INK)
        ax.set_xticks(range(3), text, fontsize=6)
        ax.set_title(f"{PERIOD[period]} period")
        ax.set_ylim(0, 0.95)
        ax.grid(axis="y")
    axes[0].set_ylabel("PR-AUC")
    save(fig, "arrival")


def training_days():
    d = pd.read_csv(TABLES / "training_days.csv")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.5, 1.65), layout="constrained")
    for period, color in [("test", BLUE), ("later", ORANGE)]:
        g = d[d["period"] == period].groupby("days")["pr_auc"]
        m = g.mean()
        ax.fill_between(m.index, g.min(), g.max(), color=color, alpha=0.15, lw=0)
        ax.plot(m.index, m, color=color, marker="o", ms=3.5, label=f"{PERIOD[period]} period")
    ax.set_xlabel("days in the training set")
    ax.set_ylabel("PR-AUC")
    ax.set_xticks(range(1, d["days"].max() + 1))
    ax.grid()
    ax.legend(loc="lower right")
    save(fig, "training_days")


def calibration():
    b = pd.read_csv(TABLES / "calibration_bins.csv")
    b = b[b["period"] == "test"]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.5, 1.65), layout="constrained")
    ax.plot([0, 1], [0, 1], color=SOFT, lw=0.7, ls=(0, (4, 3)))
    for name, color, marker in [("XGBoost", ORANGE, "s"), ("XGBoost, calibrated", BLUE, "o"),
                                ("TabPFN", AQUA, "D")]:  # fmt: skip
        g = b[(b["model"] == name) & (b["size"] >= 10)]
        ax.plot(g["mean_p"], g["share"], color=color, marker=marker, ms=3.5, lw=1.2, label=name)
    ax.set(xlabel="predicted probability", ylabel="share with impact", xlim=(0, 1), ylim=(0, 1))
    ax.grid()
    ax.legend(loc="upper left", fontsize=6, handlelength=1.3, borderaxespad=0.2)
    save(fig, "calibration")


def lost_hours():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.95), sharey=True, layout="constrained")
    for ax, name, title in [
        (axes[0], "group median | none", "median of the group"),
        (axes[1], "TabPFN | message + sensors + physics", "TabPFN"),
    ]:
        for period, color, marker in [("test", BLUE, "o"), ("later", ORANGE, "s")]:
            f = pd.read_parquet(PREDICTIONS / f"lost_vh_{period}.parquet")
            x, y = f["lost_vh"].clip(lower=0.01), f[name].clip(lower=0.01)
            ax.scatter(x, y, s=9, color=color, marker=marker, alpha=0.6, lw=0,
                       label=f"{PERIOD[period]} period")  # fmt: skip
        line = np.array([0.01, 60])
        ax.plot(line, line, color=INK, lw=0.8)
        ax.fill_between(line, line / 2, line * 2, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.set(xscale="log", yscale="log", xlim=line, ylim=line, title=title)
        ax.set_xlabel("measured (vehicle-hours)")
    axes[0].set_ylabel("predicted (vehicle-hours)")
    axes[1].legend(loc="lower right", handletextpad=0.1)
    save(fig, "lost_hours")


def value():
    c = pd.read_csv(TABLES / "value_curve.csv")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 2.75), sharex=True, sharey=True,
                             layout="constrained")  # fmt: skip
    for row, target, title in [(0, "total_vh", "all the delay"),
                               (1, "extra_vh", "delay above the usual")]:  # fmt: skip
        for col, period in enumerate(["test", "later"]):
            ax = axes[row, col]
            g = c[(c["target"] == target) & (c["period"] == period)]
            for name, color, label in [("model", BLUE, "XGBoost"), ("delay rule", AQUA, "delay rule"),
                                       ("group rate", ORANGE, "group rate")]:  # fmt: skip
                ax.plot(g["fraction"], g[name], color=color, label=label, lw=1.3)
            ax.plot(g["fraction"], g["best possible"], color=SOFT, lw=0.8, ls=(0, (2, 2)),
                    label="best possible")  # fmt: skip
            ax.plot([0, 1], [0, 1], color=GRID, lw=0.9, label="random order")
            ax.set_title(f"{title}, {PERIOD[period]} period")
            ax.grid()
            ax.set(xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes[1]:
        ax.set_xlabel("share of warnings handled first")
    fig.supylabel("share of vehicle-hours", fontsize=7.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5,
               columnspacing=1.1, handlelength=1.5)  # fmt: skip
    save(fig, "value")


def importance():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.75), layout="constrained")
    for ax, name, title, label in [
        (axes[0], "impact", "impact", "drop in PR-AUC"),
        (axes[1], "lost_vh", "hours lost before the warning", "rise of the error (log)"),
    ]:
        t = pd.read_csv(TABLES / f"importance_{name}.csv").head(8)[::-1]
        ax.barh(range(len(t)), t["drop"], xerr=t["sd"], color=BLUE, height=0.62,
                error_kw={"lw": 0.8, "ecolor": INK})  # fmt: skip
        ax.set_yticks(range(len(t)), [NAMES.get(f, f) for f in t["feature"]], fontsize=6.5)
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_xlim(0)
        ax.grid(axis="x")
    save(fig, "importance")


def waiting():
    w = pd.read_csv(TABLES / "waiting.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained")
    for period, color, marker in [("test", BLUE, "o"), ("later", ORANGE, "s")]:
        g = w[w["period"] == period]
        axes[0].plot(g["wait_min"], g["pr_auc"], color=color, marker=marker, ms=3.5,
                     label=f"{PERIOD[period]} period")  # fmt: skip
        share = 100 * g["lost_total_vh"] / g["total_vh"]
        axes[1].plot(g["wait_min"], share, color=color, marker=marker, ms=3.5)
    axes[0].set_ylabel("PR-AUC")
    axes[1].set_ylabel("delay gone while waiting (%)")
    axes[0].legend(loc="lower right")
    for ax in axes:
        ax.set_xlabel("minutes after the warning")
        ax.set_xticks([0, 5, 10, 15])
        ax.grid()
    save(fig, "waiting")


def comparison():
    """Delay with the incident and at the same place and time on other days."""
    lab = pd.read_parquet(DATA / "labels.parquet").set_index("incident")
    other = pd.read_parquet(DATA / "comparison_days.parquet").groupby("incident")
    lab = lab.join(other.agg(usual=("impact", "mean"), other_vh=("total_vh", "median")), how="inner")
    hit = lab[lab["impact"]]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.65), layout="constrained")
    edges = np.arange(0, 1.11, 0.1) - 0.05
    axes[0].hist(hit["usual"], bins=edges, color=BLUE, rwidth=0.85)
    axes[0].set(xlabel="share of other days that also\nhad delay there", ylabel="incidents with impact")
    for column, color, label in [("total_vh", ORANGE, "day of the incident"),
                                 ("other_vh", BLUE, "other days (median)")]:  # fmt: skip
        v = np.sort(hit[column].to_numpy())
        axes[1].plot(v, np.arange(1, len(v) + 1) / len(v), color=color, label=label)
    axes[1].set(xlabel="delay (vehicle-hours)", ylabel="share of incidents", xlim=(0, 120), ylim=(0, 1))
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.grid()
    save(fig, "comparison")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for figure in (coverage_map, calendar, example, clocks, patterns, feature_sets, curves, arrival,
                   training_days, calibration, lost_hours, value, importance, waiting,
                   comparison):  # fmt: skip
        print(figure.__name__, figure() or "")


if __name__ == "__main__":
    main()
