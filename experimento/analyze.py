#!/usr/bin/env python3
"""Agrega os resultados e gera as tabelas (LaTeX) e figuras do relatório.

  python analyze.py --results results --out "../Atividade AMO/resultados"

Gera em --out:
  resumo.csv                  uma linha por execução
  tab_gmean.tex               G-Mean médio por stream x detector
  tab_recall.tex              recall de cada classe por razão de desbalanceamento
  tab_deteccao.tex            drifts perdidos, alarmes falsos e atraso
  tab_ranks.tex               ranks médios de Friedman e distância crítica de Nemenyi
  tab_uso.tex                 uso da diversidade heterogênea (NH e recuperações)
  tab_wilcoxon.tex            ADWIN (original) contra cada detector, por razão (Wilcoxon pareado)
  numeros.tex                 macros com números citados no texto
  fig_curvas.pdf              G-Mean ao longo do tempo (semente 1)
  fig_tradeoff.pdf            alarmes falsos x drifts perdidos
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cdcms_cil.detectors import DETECTORS, LABELS  # noqa: E402
from cdcms_cil.evaluation import detection_metrics  # noqa: E402

STREAM_LABEL = {"sea": "SEA", "stagger": "STAGGER", "agrawal": "Agrawal"}
DRIFT_LABEL = {"abrupt": "abrupto", "gradual": "gradual"}
IR_LABEL = {0.5: "0,5:0,5", 0.2: "0,8:0,2", 0.1: "0,9:0,1"}
STREAMS = ["sea", "stagger", "agrawal"]
DRIFTS = ["abrupt", "gradual"]
IRS = [0.5, 0.2, 0.1]
# valores críticos q_0,05 de Nemenyi (Demšar, 2006)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
       10: 3.164}


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v:.{nd}f}".replace(".", ",")


def load(results_dir, tolerance):
    rows, series = [], {}
    for f in sorted(glob.glob(str(Path(results_dir) / "*.json"))):
        r = json.load(open(f))
        c, s, e = r["config"], r["summary"], r["events"]
        det = detection_metrics(r["alarms"], r["drift_points"], r["drift_width"], c["length"],
                                tolerance=tolerance)
        rows.append({
            "stream": c["stream"], "drift": c["drift"], "ir": c["minority_ratio"],
            "detector": c["detector"], "seed": c["seed"],
            "gmean": s["gmean"], "recall0": s["recall0"], "recall1": s["recall1"],
            "alarms": s["n_alarms"], "missed_rate": det["missed_rate"],
            "fa_per_1000": det["false_alarms_per_1000"], "false_alarms": det["false_alarms"],
            "delay": det["mean_delay"], "nh_formed": e["nh_formed"],
            "recoveries": e["recoveries"],
            "recovered": float(np.mean(e["recovered_models"])) if e["recovered_models"] else 0.0,
            "seconds": r["seconds"]["run"],
        })
        if c["seed"] == 1:
            series[(c["stream"], c["drift"], c["minority_ratio"], c["detector"])] = (
                r["series"], r["alarms"], r["drift_points"])
    return pd.DataFrame(rows), series


def present_detectors(df):
    return [d for d in DETECTORS if d in set(df.detector)]


def table_gmean(df, dets):
    m = df.groupby(["stream", "drift", "ir", "detector"])["gmean"].agg(["mean", "std"])
    lines = [r"\begin{tabular}{@{}lll" + "c" * len(dets) + r"@{}}", r"\toprule",
             "Stream & Drift & Razão & " + " & ".join(LABELS[d] for d in dets) + r" \\",
             r"\midrule"]
    for s in STREAMS:
        for d in DRIFTS:
            for ir in IRS:
                vals = [m.loc[(s, d, ir, det), "mean"] if (s, d, ir, det) in m.index else np.nan
                        for det in dets]
                best = np.nanmax(vals) if not all(np.isnan(vals)) else None
                cells = []
                for v in vals:
                    txt = fmt(v)
                    if best is not None and not np.isnan(v) and abs(v - best) < 5e-4:
                        txt = r"\textbf{" + txt + "}"
                    cells.append(txt)
                lines.append(f"{STREAM_LABEL[s]} & {DRIFT_LABEL[d]} & {IR_LABEL[ir]} & "
                             + " & ".join(cells) + r" \\")
        if s != STREAMS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_recall(df, dets):
    m = df.groupby(["ir", "detector"])[["recall0", "recall1", "gmean"]].mean()
    lines = [r"\begin{tabular}{@{}l" + "ccc" * len(IRS) + r"@{}}", r"\toprule",
             "& " + " & ".join(r"\multicolumn{3}{c}{" + IR_LABEL[ir] + "}" for ir in IRS) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * k, 4 + 3 * k) for k in range(len(IRS))),
             "Detector & " + " & ".join([r"Rec.\,0 & Rec.\,1 & G-Mean"] * len(IRS)) + r" \\",
             r"\midrule"]
    for det in dets:
        cells = []
        for ir in IRS:
            for col in ("recall0", "recall1", "gmean"):
                cells.append(fmt(m.loc[(ir, det), col]) if (ir, det) in m.index else "--")
        lines.append(LABELS[det] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_detection(df, dets):
    dets = [d for d in dets if d != "none"]
    lines = [r"\begin{tabular}{@{}ll" + "ccc" * len(IRS) + r"@{}}", r"\toprule",
             "& & " + " & ".join(r"\multicolumn{3}{c}{" + IR_LABEL[ir] + "}" for ir in IRS) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (3 + 3 * k, 5 + 3 * k) for k in range(len(IRS))),
             "Stream & Detector & " + " & ".join([r"Perd. & AF & Atraso"] * len(IRS)) + r" \\",
             r"\midrule"]
    g = df.groupby(["stream", "ir", "detector"])
    agg = g.agg(missed=("missed_rate", "mean"), fa=("fa_per_1000", "mean"),
                delay=("delay", lambda x: np.nanmean(x.astype(float)) if x.notna().any() else np.nan))
    for s in STREAMS:
        for k, det in enumerate(dets):
            cells = []
            for ir in IRS:
                if (s, ir, det) in agg.index:
                    r = agg.loc[(s, ir, det)]
                    cells += [fmt(100 * r.missed, 0) + r"\%", fmt(r.fa, 2), fmt(r.delay, 0)]
                else:
                    cells += ["--"] * 3
            name = STREAM_LABEL[s] if k == 0 else ""
            lines.append(f"{name} & {LABELS[det]} & " + " & ".join(cells) + r" \\")
        if s != STREAMS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def friedman(df, dets, metric):
    piv = df.groupby(["stream", "drift", "ir", "detector"])[metric].mean().unstack("detector")
    piv = piv[dets].dropna()
    ranks = piv.rank(axis=1, ascending=False).mean()
    p = (stats.friedmanchisquare(*[piv[d].values for d in dets]).pvalue
         if len(piv) > 1 and len(dets) >= 3 else np.nan)
    k, n = len(dets), len(piv)
    cd = Q05.get(k, np.nan) * math.sqrt(k * (k + 1) / (6.0 * n)) if n else np.nan
    return ranks, p, cd, n


def table_ranks(df, dets):
    res = {m: friedman(df, dets, m) for m in ("gmean", "recall0", "recall1")}
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Detector & G-Mean & Recall classe 0 & Recall classe 1 \\", r"\midrule"]
    for det in dets:
        cells = []
        for m in ("gmean", "recall0", "recall1"):
            ranks = res[m][0]
            best = ranks.min()
            txt = fmt(ranks[det], 2)
            if abs(ranks[det] - best) < 1e-9:
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        lines.append(LABELS[det] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"$p$ (Friedman) & " + " & ".join(
        f"{res[m][1]:.1e}".replace(".", ",") for m in ("gmean", "recall0", "recall1")) + r" \\")
    lines.append(r"DC (Nemenyi) & " + " & ".join(fmt(res[m][2], 2)
                                                for m in ("gmean", "recall0", "recall1")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), res


def table_usage(df, dets):
    g = df.groupby(["stream", "detector"])[["alarms", "nh_formed", "recoveries", "recovered",
                                            "seconds"]].mean()
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Stream & Detector & Alarmes & NH formados & Recuperações & Modelos recup. & Tempo (min) \\",
             r"\midrule"]
    for s in STREAMS:
        for k, det in enumerate(dets):
            if (s, det) not in g.index:
                continue
            r = g.loc[(s, det)]
            name = STREAM_LABEL[s] if k == 0 else ""
            lines.append(f"{name} & {LABELS[det]} & {fmt(r.alarms, 1)} & {fmt(r.nh_formed, 1)} & "
                         f"{fmt(r.recoveries, 1)} & {fmt(r.recovered, 1)} & {fmt(r.seconds / 60, 1)}"
                         + r" \\")
        if s != STREAMS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def figures(df, series, dets, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"adwin": "#1b6ca8", "ddm": "#d1495b", "hddm_a": "#edae49", "hddm_w": "#66a182",
              "ddm_oci": "#7b2d8e", "none": "#777777"}
    plain = {k: v.replace("$", "").replace("_", "") for k, v in LABELS.items()}

    cases = [(s, "abrupt", 0.1) for s in STREAMS]
    fig, axes = plt.subplots(len(cases), 1, figsize=(7.5, 2.4 * len(cases)), sharex=False)
    for ax, (s, d, ir) in zip(np.atleast_1d(axes), cases):
        for k, det in enumerate(dets):
            key = (s, d, ir, det)
            if key not in series:
                continue
            ser, alarms, points = series[key]
            t = np.array(ser["t"]) / 1000
            ax.plot(t, ser["gmean"], color=colors[det], lw=1.1, label=plain[det])
            if alarms:
                ax.plot(np.array(alarms) / 1000, np.full(len(alarms), -0.04 - 0.035 * k), "|",
                        color=colors[det], ms=5)
        for p in series.get((s, d, ir, dets[0]), (None, None, []))[2]:
            ax.axvline(p / 1000, color="black", ls=":", lw=0.8)
        ax.set_title(f"{STREAM_LABEL[s]}, drift {DRIFT_LABEL[d]}, razão {IR_LABEL[ir]} (semente 1)",
                     fontsize=9)
        ax.set_ylim(-0.04 - 0.035 * len(dets), 1.0)
        ax.set_ylabel("G-Mean", fontsize=8)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[-1].set_xlabel("exemplos (mil)", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_curvas.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    markers = {0.5: "o", 0.2: "s", 0.1: "^"}
    g = df[df.detector != "none"].groupby(["detector", "ir"]).agg(
        fa=("fa_per_1000", "mean"), missed=("missed_rate", "mean"))
    for (det, ir), r in g.iterrows():
        ax.scatter(r.fa, 100 * r.missed, color=colors[det], marker=markers[ir], s=40,
                   label=plain[det] if ir == 0.5 else None)
    for ir, mk in markers.items():
        ax.scatter([], [], color="gray", marker=mk, label=f"razão {IR_LABEL[ir]}")
    ax.set_xlabel("alarmes falsos por 1.000 exemplos", fontsize=8)
    ax.set_ylabel("drifts não detectados (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoff.pdf")
    plt.close(fig)


def table_wilcoxon(df, dets, ref="adwin"):
    """Diferença média de G-Mean (ref - detector) e p-valor do teste de Wilcoxon
    pareado por (stream, drift, semente), para cada razão de desbalanceamento."""
    others = [d for d in dets if d != ref]
    if ref not in dets or df.seed.nunique() < 2 or not others:
        return "% são necessárias várias sementes para esta tabela\n"
    piv = df.pivot_table(index=["stream", "drift", "ir", "seed"], columns="detector",
                         values="gmean")
    lines = [r"\begin{tabular}{@{}l" + "cc" * len(IRS) + r"@{}}", r"\toprule",
             "& " + " & ".join(r"\multicolumn{2}{c}{" + IR_LABEL[ir] + "}" for ir in IRS) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * k, 3 + 2 * k) for k in range(len(IRS))),
             "Detector & " + " & ".join([r"$\Delta$ & $p$"] * len(IRS)) + r" \\", r"\midrule"]
    for det in others:
        cells = []
        for ir in IRS:
            q = piv.xs(ir, level="ir")[[ref, det]].dropna()
            diff = q[ref] - q[det]
            try:
                pv = stats.wilcoxon(q[ref], q[det]).pvalue
            except ValueError:
                pv = float("nan")
            ptxt = f"{pv:.1e}".replace(".", ",") if pv < 0.05 else fmt(pv, 2)
            if pv < 0.05:
                ptxt = r"\textbf{" + ptxt + "}"
            cells += [("+" if diff.mean() > 0 else "") + fmt(diff.mean(), 3), ptxt]
        lines.append(f"{LABELS[det]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="../Atividade AMO/resultados")
    ap.add_argument("--tolerance", type=int, default=5000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, series = load(a.results, a.tolerance)
    if df.empty:
        sys.exit("nenhum resultado encontrado")
    dets = present_detectors(df)
    df.to_csv(out / "resumo.csv", index=False)

    (out / "tab_gmean.tex").write_text(table_gmean(df, dets))
    (out / "tab_recall.tex").write_text(table_recall(df, dets))
    (out / "tab_deteccao.tex").write_text(table_detection(df, dets))
    ranks_tex, res = table_ranks(df, dets)
    (out / "tab_ranks.tex").write_text(ranks_tex)
    (out / "tab_uso.tex").write_text(table_usage(df, dets))
    (out / "tab_wilcoxon.tex").write_text(table_wilcoxon(df, dets))
    figures(df, series, dets, out)

    seeds = sorted(df.seed.unique())
    n_exec = len(df)
    macros = {
        "NumExecucoes": str(n_exec),
        "NumSementes": str(len(seeds)),
        "NumStreams": str(res["gmean"][3]),
        "TempoMedioMin": fmt(df.seconds.mean() / 60, 1),
        "TempoMaxMin": fmt(df.seconds.max() / 60, 1),
        "TempoTotalHoras": fmt(df.seconds.sum() / 3600, 1),
        "Tolerancia": f"{a.tolerance:,}".replace(",", "."),
        "FriedmanPGMean": f"{res['gmean'][1]:.1e}".replace(".", ","),
        "NemenyiCD": fmt(res["gmean"][2], 2),
    }
    (out / "numeros.tex").write_text("\n".join(
        rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")

    print(f"{n_exec} execuções, sementes {seeds}, detectores {dets}")
    print("ranks médios (G-Mean):", res["gmean"][0].round(2).to_dict(),
          "p =", res["gmean"][1], "DC =", round(res["gmean"][2], 2))
    print(f"arquivos gerados em {out}")


if __name__ == "__main__":
    main()
