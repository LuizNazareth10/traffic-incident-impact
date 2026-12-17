"""The tables and the numbers of the paper, written as LaTeX in results/latex/."""

import json

import pandas as pd

from experiments.figures import NAMES, typical_accident
from experiments.train import PREDICTIONS
from incident_impact.config import DATA, RESULTS, TABLES

LATEX = RESULTS / "latex"
PERIODS = {"train": "Training", "test": "Test", "later": "Later"}
BEST = "message + sensors"
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def write(name, text):
    (LATEX / name).write_text(text, encoding="utf-8", newline="\n")


def table(name, caption, label, columns, head, body, size=r"\footnotesize", sep="4pt", note=""):
    write(
        f"{name}.tex",
        "\n".join(
            [
                r"\begin{table}[t]",
                r"\centering",
                rf"\caption{{{caption}}}",
                rf"\label{{tab:{label}}}",
                size,
                rf"\setlength{{\tabcolsep}}{{{sep}}}",
                rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
                r"\toprule",
                *([head] if isinstance(head, str) else head),
                r"\midrule",
                *body,
                r"\bottomrule",
                r"\end{tabular}",
                *([note] if note else []),
                r"\end{table}",
                "",
            ]
        ),
    )


def line(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def bold(text, on=True):
    return rf"\textbf{{{text}}}" if on else text


def signed(x, digits=2):
    return f"${x:+.{digits}f}$"


def interval(r, digits=2):
    return rf"\mbox{{[{signed(r['low'], digits)}, {signed(r['high'], digits)}]}}"


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def day_text(t):
    return f"{t.day} {t:%B}"


def volume(m):
    inc = pd.read_parquet(DATA / "incidents.parquet")
    lab = pd.read_parquet(DATA / "labels.parquet")
    speeds = pd.read_parquet(DATA / "speeds.parquet", columns=["site_id"])
    runs = pd.read_parquet(DATA / "runs.parquet")
    t = pd.read_parquet(DATA / "features.parquet")
    hours = (runs["end"] - runs["start"]).dt.total_seconds().sum() / 3600
    gb = json.loads((RESULTS / "volume.json").read_text())
    body = [
        line("raw", "files of the speed feed", f"{gb['speed_files']:,}", f"{gb['raw_gb']:.1f} GB"),
        line("", "reads of the situations feed", f"{gb['situation_reads']:,}", f"{gb['raw_messages_gb']:.2f} GB"),
        line("silver", "speeds of one sensor in one minute", f"{gb['readings'] / 1e6:.0f} million",
             f"{gb['silver_gb']:.1f} GB"),
        line("", "versions of messages", f"{gb['messages']:,}", ""),
        line("", "measuring points in the sensor table", f"{gb['sensors']:,}", ""),
        line("gold", "incidents after joining messages", f"{len(inc):,}", ""),
        line("", "speeds in the window of an incident", f"{len(speeds) / 1e6:.1f} million",
             f"{(DATA / 'speeds.parquet').stat().st_size / 1e6:.0f} MB"),
        line("features", "incidents that can be evaluated", f"{len(lab):,}",
             f"{(DATA / 'features.parquet').stat().st_size / 1e6:.1f} MB"),
        line("", "of these, with impact", f"{int(lab['impact'].sum()):,}", ""),
    ]  # fmt: skip
    table("tab_volume", "Volume in each layer of the pipeline.", "volume", "llrr",
          line("Layer", "Content", "Rows", "Size on disk"), body)  # fmt: skip
    m |= {
        "NumAllInc": f"{len(inc):,}",
        "NumInc": f"{len(lab):,}",
        "NumImp": f"{int(lab['impact'].sum()):,}",
        "NumHours": f"{hours:.0f}",
        "NumRuns": len(runs),
        "NumSpeedFiles": f"{gb['speed_files']:,}",
        "RawGb": f"{gb['raw_gb']:.0f}",
        "FirstDay": day_text(runs["start"].min()),
        "LastDay": day_text(runs["end"].max()),
        "NumReadingsMi": f"{gb['readings'] / 1e6:.0f}",
        "NumMessages": f"{gb['messages']:,}",
        "NumSensorsUsed": f"{len(pd.read_parquet(DATA / 'sensors.parquet')):,}",
        "WarnAgeMed": f"{t['warning_age_s'].median():.0f}",
        "ReadAgeMed": f"{t['reading_age_s'].median():.0f}",
        "WarnAgePninety": f"{t['warning_age_s'].quantile(0.9) / 60:.0f}",
        "PctBeforeStart": f"{100 * (t['reading_age_s'] > t['warning_age_s']).mean():.0f}",
        "NumNoReading": f"{int((t['sensors_reading'] == 0).sum()):,}",
        "SensorsMed": f"{t['n_sensors'].median():.0f}",
        "SectionMed": f"{t['section_km'].median():.1f}",
    }


def periods(m):
    t = pd.read_parquet(DATA / "features.parquet")
    body = []
    for s, name in PERIODS.items():
        g = t[t["split"] == s]
        day = pd.to_datetime(g["day"])
        hit = g[g["impact"]]
        first, last = day.min(), day.max()
        days = f"{first.day} {first:%b} -- {last.day} {last:%b}"
        accidents = 100 * (g["category"] == "accident").mean()
        body.append(line(name, days, g["day"].nunique(), f"{len(g):,}", f"{len(hit)} ({100 * len(hit) / len(g):.1f}\\%)",
                         f"{accidents:.0f}\\%",
                         f"{hit['lost_vh'].median():.2f}", f"{hit['total_vh'].median():.1f}"))  # fmt: skip
        key = {"train": "Train", "test": "Test", "later": "Later"}[s]
        m |= {
            f"Num{key}": f"{len(g):,}",
            f"Imp{key}": len(hit),
            f"NoImp{key}": f"{len(g) - len(hit):,}",
            f"PctImp{key}": f"{100 * len(hit) / len(g):.0f}",
            f"Days{key}": g["day"].nunique(),
            f"DaysWord{key}": WORDS[g["day"].nunique()] if g["day"].nunique() <= 12 else g["day"].nunique(),
            f"{key}FirstDay": day_text(first),
            f"{key}LastDay": day_text(last),
            f"LostMed{key}": f"{hit['lost_vh'].median():.2f}",
            f"TotalMed{key}": f"{hit['total_vh'].median():.1f}",
        }
    table("tab_periods", "The three periods. The medians are over the incidents with impact.",
          "periods", "llrrrrrr",
          [r" & & & & & & \multicolumn{2}{c}{Median (v$\cdot$h)} \\",
           r"\cmidrule(l){7-8}",
           line("Period", "Dates", "Days", "Incidents", "With impact", "Accidents", "Lost", "Total")],
          body, sep="3.2pt")  # fmt: skip
    by = t.groupby("category")["impact"].mean() * 100
    m |= {"RateAcc": f"{by['accident']:.0f}", "RateObs": f"{by['obstruction']:.0f}",
          "RateStop": f"{by['stopped vehicle']:.0f}"}  # fmt: skip


ORDER = ["linear", "kNN", "tree", "forest", "XGBoost", "MLP", "deep MLP", "TabPFN"]


def classification(m):
    c = read("classification").set_index(["model", "features", "period"])
    body = []
    best = {p: c.xs(BEST, level="features").xs(p, level="period")["pr_auc"].max() for p in ["test", "later"]}
    cv = c.xs(BEST, level="features").xs("test", level="period")["cv_pr_auc"].max()
    for name in ["always no", "group rate", "delay rule", *ORDER]:
        f = BEST if name in ORDER else "none"
        a, b = c.loc[(name, f, "test")], c.loc[(name, f, "later")]
        no = name == "always no"
        cells = [name, "--" if no else bold(f"{a['cv_pr_auc']:.2f}", a["cv_pr_auc"] == cv)]
        for r, p in [(a, "test"), (b, "later")]:
            cells += [bold(f"{r['pr_auc']:.2f}", r["pr_auc"] == best[p]), f"{r['roc_auc']:.2f}",
                      f"{100 * r['accuracy']:.0f}", "--" if no else f"{100 * r['precision']:.0f}",
                      f"{100 * r['recall']:.0f}", "--" if no else f"{r['f1']:.2f}"]  # fmt: skip
        if name == "linear":
            body.append(r"\midrule")
        body.append(line(*cells))
    table("tab_impact",
          "Impact, with the message and the sensors. Val.\\ is the PR-AUC in the validation. Acc., Pr.\\ and Re.\\ "
          "are accuracy, precision and recall in \\%.", "impact", "lrrrrrrrrrrrrr",
          [r" & & \multicolumn{6}{c}{Test period} & \multicolumn{6}{c}{Later period} \\",
           r"\cmidrule(lr){3-8}\cmidrule(l){9-14}",
           line("Model", "Val.", *["PR", "ROC", "Acc.", "Pr.", "Re.", "F1"] * 2)],
          body, sep="3pt")  # fmt: skip
    for p, key in [("test", "Test"), ("later", "Later")]:
        x, g, n = (
            c.loc[("XGBoost", BEST, p)],
            c.loc[("group rate", "none", p)],
            c.loc[("always no", "none", p)],
        )
        f = pd.read_parquet(PREDICTIONS / f"impact_{p}.parquet")
        alarm = f[f"XGBoost | {BEST}"] >= x["threshold"]
        m |= {
            f"Pr{key}": f"{x['pr_auc']:.2f}", f"Roc{key}": f"{x['roc_auc']:.2f}", f"Acc{key}": f"{100 * x['accuracy']:.0f}",
            f"Prec{key}": f"{100 * x['precision']:.0f}", f"Rec{key}": f"{100 * x['recall']:.0f}", f"Fone{key}": f"{x['f1']:.2f}",
            f"Bal{key}": f"{100 * x['balanced_accuracy']:.0f}",
            f"Hits{key}": int((alarm & f["impact"]).sum()), f"False{key}": int((alarm & ~f["impact"]).sum()),
            f"Alarms{key}": int(alarm.sum()), f"PctAlarms{key}": f"{100 * alarm.mean():.0f}",
            f"PrGroup{key}": f"{g['pr_auc']:.2f}", f"RocGroup{key}": f"{g['roc_auc']:.2f}",
            f"PrRule{key}": f"{c.loc[('delay rule', 'none', p), 'pr_auc']:.2f}",
            f"PrRandom{key}": f"{n['pr_auc']:.2f}", f"PrMsg{key}": f"{c.loc[('XGBoost', 'message', p), 'pr_auc']:.2f}",
            f"PrPhys{key}": f"{c.loc[('XGBoost', 'message + sensors + physics', p), 'pr_auc']:.2f}",
            f"PrLinear{key}": f"{c.loc[('linear', BEST, p), 'pr_auc']:.2f}",
            f"PrTree{key}": f"{c.loc[('tree', BEST, p), 'pr_auc']:.2f}",
            f"PrPfn{key}": f"{c.loc[('TabPFN', BEST, p), 'pr_auc']:.2f}",
            f"PrDeep{key}": f"{c.loc[('deep MLP', BEST, p), 'pr_auc']:.2f}",
        }  # fmt: skip
        m["AccAlwaysNo" + ("" if p == "test" else "Later")] = f"{100 * n['accuracy']:.0f}"
    m |= {"CvXgb": f"{c.loc[('XGBoost', BEST, 'test'), 'cv_pr_auc']:.2f}",
          "CvPfn": f"{c.loc[('TabPFN', BEST, 'test'), 'cv_pr_auc']:.2f}",
          "CvDeep": f"{c.loc[('deep MLP', BEST, 'test'), 'cv_pr_auc']:.2f}",
          "Threshold": f"{c.loc[('XGBoost', BEST, 'test'), 'threshold']:.2f}"}  # fmt: skip


PAIRS = [
    ("XGBoost - group rate", "XGBoost $-$ group rate", "Group"),
    ("XGBoost - delay rule", "XGBoost $-$ delay rule", "Rule"),
    ("sensors - message", "with $-$ without sensors", "Sens"),
    ("physics - sensors", "with $-$ without physics", "Phys"),
    ("deep MLP - XGBoost", "deep MLP $-$ XGBoost", "Deep"),
    ("TabPFN - XGBoost", "TabPFN $-$ XGBoost", "Pfn"),
]


def comparisons(m):
    c = read("comparisons").set_index(["target", "resampled", "pair", "period"])
    body = []
    for pair, title, key in PAIRS:
        rows = [c.loc[("impact", "incidents", pair, p)] for p in ["test", "later", "both"]]
        body.append(line(title, *(x for r in rows for x in (signed(r["difference"]), interval(r)))))
        for r, p in zip(rows, ["Test", "Later", "Both"], strict=True):
            m |= {f"Diff{key}{p}": signed(r["difference"]), f"Ci{key}{p}": interval(r)}
        d = c.loc[("impact", "days", pair, "both")]
        m |= {f"CiDay{key}": interval(d)}
    table("tab_comparisons", "Differences in PR-AUC, with 95\\% intervals. The lines with and without sensors or physics are XGBoost.", "comparisons",
          "lrcrcrc",
          [r" & \multicolumn{2}{c}{Test} & \multicolumn{2}{c}{Later} & \multicolumn{2}{c}{Both} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
           line("Comparison", *["diff.", "interval"] * 3)],
          body, size=r"\scriptsize", sep="2.6pt")  # fmt: skip
    names = [
        ("XGBoost - group median", "XgbMed"),
        ("TabPFN - group median", "PfnMed"),
        ("TabPFN - XGBoost", "PfnXgb"),
    ]
    for target, t in [("lost_vh", "Lost"), ("total_vh", "Total")]:
        for p in ["test", "later"]:
            for pair, key in names:
                r = c.loc[(target, "incidents", pair, p)]
                k = f"{t}{key}{p.capitalize()}"
                m |= {f"Diff{k}": signed(r["difference"], 3), f"Ci{k}": interval(r, 3)}


def regression(m):
    full = "message + sensors + physics"
    cells = {name: [name] for name in ["group median", *ORDER]}
    for target, key in [("lost_vh", "Lost"), ("total_vh", "Total")]:
        c = read(f"regression_{target}").set_index(["model", "features", "period"])
        top = c.xs(full, level="features").xs("test", level="period")["cv_log_mae"].min()
        digits = 2 if key == "Lost" else 1
        for name in cells:
            f = full if name in ORDER else "none"
            a, b = c.loc[(name, f, "test")], c.loc[(name, f, "later")]
            cv = "--" if pd.isna(a["cv_log_mae"]) else bold(f"{a['cv_log_mae']:.3f}", a["cv_log_mae"] == top)
            cells[name].append(cv)
            for r in (a, b):
                cells[name] += [f"{r['median_error']:.{digits}f}", f"{100 * r['within_2x']:.0f}"]
        for name, k in [("group median", "Med"), ("XGBoost", "Xgb"), ("TabPFN", "Pfn"), ("linear", "Lin")]:
            f = full if name in ORDER else "none"
            for p, q in [("test", "Test"), ("later", "Later")]:
                r = c.loc[(name, f, p)]
                m |= {f"{key}Err{k}{q}": f"{r['median_error']:.{digits}f}",
                      f"{key}Rtwo{k}{q}": f"${r['r2_log']:.2f}$", f"{key}Two{k}{q}": f"{100 * r['within_2x']:.0f}"}  # fmt: skip
        for p in ["test", "later"]:
            m[f"Num{key}{p.capitalize()}"] = len(pd.read_parquet(PREDICTIONS / f"{target}_{p}.parquet"))
    table("tab_regression",
          "The two targets in vehicle-hours, with all features. Val.\\ is the error in the validation (log scale, "
          "lower is better), Err.\\ is the median absolute error in vehicle-hours and $2\\times$ is the share (\\%) of "
          "predictions between half and twice the measured value.", "regression", "lrrrrrrrrrr",
          [r" & \multicolumn{5}{c}{Hours lost before the warning} & \multicolumn{5}{c}{Total delay} \\",
           r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
           r" & & \multicolumn{2}{c}{Test} & \multicolumn{2}{c}{Later} & & \multicolumn{2}{c}{Test} & \multicolumn{2}{c}{Later} \\",
           line("Model", *["Val.", "Err.", r"$2\times$", "Err.", r"$2\times$"] * 2)],
          [line(*x) for x in cells.values()])  # fmt: skip


def types(m):
    t = read("types").set_index(["period", "group"])
    body = []
    names = [("all", "all incidents", "All"), ("accident", "accident", "Acc"), ("obstruction", "obstruction", "Obs"),
             ("stopped vehicle", "stopped vehicle", "Stop"), ("peak hours", "peak hours", "Peak"),
             ("other hours", "other hours", "Off")]  # fmt: skip
    for g, name, key in names:
        cells = [name]
        for p, q in [("test", "Test"), ("later", "Later")]:
            if (p, g) not in t.index:
                cells += ["--"] * 5
                continue
            r = t.loc[(p, g)]
            cells += [int(r["incidents"]), int(r["impact"]), f"{r['pr_auc_group_rate']:.2f}", f"{r['pr_auc']:.2f}",
                      f"{r['roc_auc']:.2f}"]  # fmt: skip
            m |= {f"PrType{key}{q}": f"{r['pr_auc']:.2f}", f"RocType{key}{q}": f"{r['roc_auc']:.2f}"}
        body.append(line(*cells))
        if g in ("all", "stopped vehicle"):
            body.append(r"\midrule")
    table("tab_types", "Scores of XGBoost by type of incident and period of the day. Rate is the PR-AUC of the group rate.",
          "types", "lrrrrrrrrrr",
          [r" & \multicolumn{5}{c}{Test period} & \multicolumn{5}{c}{Later period} \\",
           r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
           line("Group", *["$n$", "Impact", "Rate", "PR", "ROC"] * 2)], body, sep="3.5pt")  # fmt: skip
    kinds = t[t.index.get_level_values("group").isin(["accident", "obstruction", "stopped vehicle"])][
        "roc_auc"
    ]
    m |= {"RocKindMin": f"{kinds.min():.2f}", "RocKindMax": f"{kinds.max():.2f}"}
    days = t[t.index.get_level_values("group").str.startswith("20")]
    m |= {"DayMin": f"{days['pr_auc'].min():.2f}", "DayMax": f"{days['pr_auc'].max():.2f}",
          "RocDayMin": f"{days['roc_auc'].min():.2f}", "RocDayMax": f"{days['roc_auc'].max():.2f}"}  # fmt: skip


def labels(m):
    t = read("label")
    text = {
        "60 s for 5 min, counted after the warning": "60 s, 5 min, after warning",
        "60 s for 5 min, not usual on other days": "60 s, 5 min, unusual",
        "60 s per km for 5 min": "60 s per km, 5 min",
    }
    test, later = (t[t["period"] == p].set_index("label") for p in ("test", "later"))
    body = []
    for name in test.index:
        a, b = test.loc[name], later.loc[name]
        cells = [text.get(name, name.replace(" for", ","))]
        for r in (a, b):
            cells += [f"{100 * r['share']:.0f}", f"{r['pr_auc_group_rate']:.2f}", f"{r['pr_auc']:.2f}",
                      f"{r['roc_auc']:.2f}"]  # fmt: skip
        cells = [bold(x) for x in cells] if name == "60 s for 5 min" else cells
        body.append(line(*cells))
        if name == "120 s for 10 min":
            body.append(r"\midrule")
    table("tab_definitions", "Other definitions of impact. Share is the percentage of incidents with "
          "impact, and Rate is the PR-AUC of the group rate.", "definitions", "lrrrrrrrr",
          [r" & \multicolumn{4}{c}{Test period} & \multicolumn{4}{c}{Later period} \\",
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
           line("Definition", *["Share", "Rate", "PR", "ROC"] * 2)], body)  # fmt: skip
    for name, key in [("60 s for 5 min, not usual on other days", "Unusual"), ("60 s per km for 5 min", "Km"),
                      ("60 s for 5 min, counted after the warning", "After"), ("30 s for 3 min", "Easy"),
                      ("120 s for 10 min", "Hard")]:  # fmt: skip
        for r, p in [(test, "Test"), (later, "Later")]:
            if name in r.index:
                m |= {f"PrLab{key}{p}": f"{r.loc[name, 'pr_auc']:.2f}", f"RocLab{key}{p}": f"{r.loc[name, 'roc_auc']:.2f}",
                      f"ShareLab{key}{p}": f"{100 * r.loc[name, 'share']:.0f}",
                      f"PrLabRate{key}{p}": f"{r.loc[name, 'pr_auc_group_rate']:.2f}"}  # fmt: skip
    limits = t[~t["label"].str.contains(",|per km")]["roc_auc"]
    m |= {"RocLabMin": f"{limits.min():.2f}", "RocLabMax": f"{limits.max():.2f}"}


def waiting(m):
    w = read("waiting").set_index(["wait_min", "period"])
    body = []
    for k in [0, 5, 10, 15]:
        cells = [f"{k} min"]
        for p, q in [("test", "Test"), ("later", "Later")]:
            r = w.loc[(k, p)]
            share = 100 * r["lost_total_vh"] / r["total_vh"]
            cells += [f"{r['pr_auc']:.2f}", f"{r['roc_auc']:.2f}", f"{r['lost_median_vh']:.1f}", f"{r['lost_total_vh']:,.0f}",
                      f"{share:.0f}"]  # fmt: skip
            m |= {f"PrWait{WORDS[k].capitalize() if k < 11 else 'Fifteen'}{q}": f"{r['pr_auc']:.2f}",
                  f"LostWait{WORDS[k].capitalize() if k < 11 else 'Fifteen'}{q}": f"{r['lost_total_vh']:,.0f}",
                  f"ShareWait{WORDS[k].capitalize() if k < 11 else 'Fifteen'}{q}": f"{share:.0f}"}  # fmt: skip
        body.append(line(*cells))
    table("tab_waiting", "Waiting some minutes after the warning before the prediction. Med.\\ and Sum are the delay "
          "that passes during the wait, per incident with impact and in total (vehicle-hours). \\% is its share of all the delay.",
          "waiting", "lrrrrrrrrrr",
          [r" & \multicolumn{5}{c}{Test period} & \multicolumn{5}{c}{Later period} \\",
           r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
           line("Wait", *["PR", "ROC", "Med.", "Sum", r"\%"] * 2)], body)  # fmt: skip


def value(m):
    v = read("value").set_index(["period", "target", "fraction"])
    body = []
    for target, title, t in [
        ("total_vh", "All the delay", "Total"),
        ("extra_vh", "Delay above the usual of the place", "Extra"),
        ("lost_vh", "Delay before the warning", "Lost"),
    ]:
        body.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for k in [0.05, 0.1, 0.2, 0.3]:
            cells = [f"first {100 * k:.0f}\\%"]
            for p, q in [("test", "Test"), ("later", "Later")]:
                r = v.loc[(p, target, k)]
                ways = [r["group rate"], r["delay rule"], r["model"]]
                cells += [bold(f"{100 * x:.0f}", x == max(ways)) for x in ways] + [
                    f"{100 * r['best possible']:.0f}"
                ]
                w = {0.05: "Five", 0.1: "Ten", 0.2: "Twenty", 0.3: "Thirty"}[k]
                m |= {f"Cov{t}{w}{q}": f"{100 * r['model']:.0f}", f"CovGroup{t}{w}{q}": f"{100 * r['group rate']:.0f}",
                      f"CovRule{t}{w}{q}": f"{100 * r['delay rule']:.0f}",
                      f"CovBest{t}{w}{q}": f"{100 * r['best possible']:.0f}",
                      f"Gain{t}{w}{q}": f"{100 * r['gain']:+.0f}".replace("+", ""),
                      f"GainCi{t}{w}{q}": rf"\mbox{{[{100 * r['low']:.0f}, {100 * r['high']:.0f}]}}".replace("-", "$-$")}  # fmt: skip
                m |= {f"Hours{t}{q}": f"{r['hours']:,.0f}"}
            if k in (0.1, 0.2):
                body.append(line(*cells))
        if t != "Lost":
            body.append(r"\midrule")
    table("tab_value", "Share of the vehicle-hours (\\%) found in the first warnings of the list, for four ways of ordering it. "
          "Best is the order that knows the answer.", "value", "lrrrrrrrr",
          [r" & \multicolumn{4}{c}{Test period} & \multicolumn{4}{c}{Later period} \\",
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
           line("Warnings", *["Rate", "Rule", "XGB", "Best"] * 2)], body)  # fmt: skip
    for p, q in [("test", "Test"), ("later", "Later")]:
        lost, total = (v.loc[(p, t, 0.2), "hours"] for t in ("lost_vh", "total_vh"))
        m[f"PctLostOfTotal{q}"] = f"{100 * lost / total:.0f}"


def arrival(m):
    a = read("arrival").set_index(["features", "period"])
    pairs = json.loads((RESULTS / "arrival.json").read_text())
    for name, key in [("joined by arrival", "Right"), ("joined by measurement, reported", "Rep"),
                      ("joined by measurement, in use", "Use")]:  # fmt: skip
        for p, q in [("test", "Test"), ("later", "Later")]:
            m |= {
                f"PrArr{key}{q}": f"{a.loc[(name, p), 'pr_auc']:.2f}",
                f"RocArr{key}{q}": f"{a.loc[(name, p), 'roc_auc']:.2f}",
            }
    for p, q in [("test", "Test"), ("later", "Later")]:
        for pair, key in [("in_use_minus_reported", "Use"), ("reported_minus_ours", "Rep")]:
            r = pairs[p][pair]
            m |= {f"DiffArr{key}{q}": signed(r["difference"]), f"CiArr{key}{q}": interval(r)}


def others(m):
    s = read("seeds").groupby("period")["pr_auc"].agg(["mean", "std", "min", "max"])
    d = read("training_days")
    c = read("calibration").set_index(["model", "period"])
    for p, q in [("test", "Test"), ("later", "Later")]:
        m |= {f"Seed{k.capitalize()}{q}": f"{s.loc[p, k]:.2f}" for k in ("min", "max", "mean")}
        g = d[d["period"] == p].groupby("days")["pr_auc"].mean()
        m |= {
            f"Days{w}{q}": f"{g[n]:.2f}"
            for n, w in [(1, "One"), (2, "Two"), (5, "Five"), (8, "Eight")]
            if n in g
        }
        m[f"DaysAll{q}"] = f"{g.iloc[-1]:.2f}"
        for name, key in [
            ("XGBoost", "Raw"),
            ("XGBoost, calibrated", "Cal"),
            ("TabPFN", "Pfn"),
            ("group rate", "Rate"),
        ]:
            if (name, p) in c.index:
                r = c.loc[(name, p)]
                m |= {f"Brier{key}{q}": f"{r['brier']:.3f}", f"Gap{key}{q}": f"{r['calibration_error']:.2f}"}
    k = read("later_type").set_index("period")
    inc = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")
    t = pd.read_parquet(DATA / "features.parquet").set_index("incident")
    inc = inc.loc[t.index]
    case = t.loc[typical_accident(t)]
    delay = pd.read_parquet(DATA / "delay.parquet")
    delay = delay[delay["incident"] == case.name]
    peak = delay.loc[delay["delay_s"].idxmax()]
    m |= {
        "TypeChanged": int((inc["category"] != inc["final_category"]).sum()),
        "TypeChangedTest": int(k.loc["test", "changed"]),
        "TypeChangedImpTest": int(k.loc["test", "changed_impact"]),
        "TypeOursTest": f"{k.loc['test', 'ours']:.3f}",
        "TypeRepTest": f"{k.loc['test', 'reported']:.3f}",
        "ExWarnSec": f"{case['warning_age_s']:.0f}",
        "ExReadSec": f"{case['reading_age_s']:.0f}",
        "ExVh": f"{case['total_vh']:.0f}",
        "ExPeakSec": f"{peak['delay_s']:.0f}",
        "ExPeakMin": f"{(peak['t'] - inc.loc[case.name, 't_start']).total_seconds() / 60:.0f}",
    }

    text = (TABLES / "surrogate_tree.txt").read_text()
    same = text.split("test ")[1].split(",")[0], text.split("later ")[1].split("\n")[0]
    m |= {"TreeTest": f"{100 * float(same[0]):.0f}", "TreeLater": f"{100 * float(same[1]):.0f}"}

    lab = pd.read_parquet(DATA / "labels.parquet").set_index("incident")
    o = pd.read_parquet(DATA / "comparison_days.parquet").groupby("incident")
    o = lab.join(
        o.agg(usual=("impact", "mean"), other_vh=("total_vh", "median"), n=("days", "size")), how="inner"
    )
    hit = o[o["impact"]]
    no = o[~o["impact"]]
    m |= {
        "OtherN": len(hit), "OtherDays": f"{hit['n'].median():.0f}", "OtherShare": f"{100 * hit['usual'].mean():.0f}",
        "OtherShareNo": f"{100 * no['usual'].mean():.0f}", "OtherNever": f"{100 * (hit['usual'] == 0).mean():.0f}",
        "OtherHalf": f"{100 * (hit['usual'] >= 0.5).mean():.0f}",
        "OtherVh": f"{hit['other_vh'].sum():,.0f}", "OtherOwnVh": f"{hit['total_vh'].sum():,.0f}",
        "OtherPct": f"{100 * hit['other_vh'].sum() / hit['total_vh'].sum():.0f}",
        "OtherMed": f"{hit['other_vh'].median():.1f}", "OtherOwnMed": f"{hit['total_vh'].median():.1f}",
    }  # fmt: skip


UNITS = {"s": " s", "pct": r"\%", "vh": " v$\\cdot$h", "km": " km", "kmh": " km/h", "vpm": " veh/min"}


def question(node):
    f = node["feature"]
    if f.startswith(("category_", "subtype_", "carriageway_")):
        return f.split("_", 1)[1] + "?", "no", "yes"
    unit = UNITS.get(f.rsplit("_", 1)[-1], "")
    digits = 1 if f in ("section_km", "delay_per_km") else 0
    return f"{NAMES.get(f, f)} $\\leq$ {node['limit']:.{digits}f}{unit}?", "yes", "no"


def surrogate(m):
    """The small tree as a TikZ picture."""
    tree = json.loads((TABLES / "surrogate_tree.json").read_text())
    out, leaves = [], []

    def depth(n):
        return 0 if "feature" not in n else 1 + max(depth(n["yes"]), depth(n["no"]))

    def place(n, name, level):
        if "feature" not in n:
            x = len(leaves) * 1.52
            leaves.append(name)
            alert = n["alert"] >= 0.5
            style = "alert" if alert else "calm"
            out.append(rf"\node[{style}] ({name}) at ({x:.2f},{-1.3 * level:.2f}) "
                       rf"{{{'alert' if alert else 'no alert'}\\{n['size']}}};")  # fmt: skip
            return x
        text, left, right = question(n)
        a, b = place(n["yes"], name + "l", level + 1), place(n["no"], name + "r", level + 1)
        x = (a + b) / 2
        out.append(rf"\node[ask] ({name}) at ({x:.2f},{-1.3 * level:.2f}) {{{text}}};")
        out.append(rf"\draw[arr] ({name}) -- node[lab] {{{left}}} ({name}l);")
        out.append(rf"\draw[arr] ({name}) -- node[lab] {{{right}}} ({name}r);")
        return x

    place(tree, "n", 0)
    nodes = [x for x in out if x.startswith(r"\node")] + [x for x in out if not x.startswith(r"\node")]
    write("fig_tree.tex", "\n".join([
        r"\begin{figure}[t]", r"\centering",
        r"\begin{tikzpicture}[font=\scriptsize,",
        r"  ask/.style={draw=black!50, rounded corners=1.5pt, align=center, text width=20mm, inner sep=2pt, fill=white},",
        r"  alert/.style={draw=orange!80!red, fill=orange!18, rounded corners=1.5pt, align=center, text width=11.5mm, inner sep=2pt},",
        r"  calm/.style={draw=blue!55!black!60, fill=blue!7, rounded corners=1.5pt, align=center, text width=11.5mm, inner sep=2pt},",
        r"  arr/.style={-{Stealth[length=3.5pt]}, black!60}, lab/.style={fill=white, inner sep=1pt, font=\scriptsize\itshape, text=black!65}]",
        *nodes, r"\end{tikzpicture}",
        r"\caption{A tree of three levels that imitates XGBoost. The number in each leaf is how many training incidents fall there.}",
        r"\label{fig:tree}", r"\end{figure}", ""]))  # fmt: skip


def cases(m):
    t = read("cases")
    body = []
    for r in t.itertuples():
        body.append(line(r.case, r.category, f"{int(r.hour)}:{int(r.hour % 1 * 60):02d}", f"{r.section_km:.1f}",
                         f"{r.delay_max_10min_s:.0f}", f"${r.largest_drop_pct:.0f}$", f"{r.probability:.2f}",
                         f"{r.past_with_impact} of 5"))  # fmt: skip
        m |= {f"Case{r.case.title().replace(' ', '')}P": f"{r.probability:.2f}"}
    table("tab_cases", "Three incidents of the test period and their five most similar past incidents. The model says yes "
          "from a probability of \\Threshold{}.", "cases", "llrrrrrr",
          line("Result", "Type", "Hour", "Section", "Delay", "Drop", "Prob.", "Similar past") + "\n"
          + line("", "", "", "(km)", "(s)", r"(\%)", "", "with impact"), body)  # fmt: skip


def parameters(m):
    p = json.loads((RESULTS / "parameters.json").read_text())["impact"][f"XGBoost | {BEST}"]
    m |= {"XgbDepth": int(p["m__max_depth"]), "XgbRate": f"{p['m__learning_rate']:.3f}",
          "XgbSub": f"{p['m__subsample']:.2f}", "XgbCol": f"{p['m__colsample_bytree']:.2f}",
          "XgbChild": int(p["m__min_child_weight"])}  # fmt: skip


def main():
    LATEX.mkdir(parents=True, exist_ok=True)
    m = {}
    for part in (volume, periods, classification, comparisons, regression, types, labels, waiting, value, arrival,
                 others, parameters, cases, surrogate):  # fmt: skip
        part(m)
    macros = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    write("macros.tex", macros)
    print(len(m), "numbers")


if __name__ == "__main__":
    main()
