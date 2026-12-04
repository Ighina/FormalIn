"""Figures and LaTeX tables for the ACL draft (paper/).

Reads the frozen snapshots in scripts/paper_data/:
  formalin_data.json  -- output of scripts/build_formalin.py (FormalIn page, built 2026-11-26)
  patch_results.json  -- copy of runs/af_ctx/patch_results.json

Usage (from the repository root):
  NUMPY_MADVISE_HUGEPAGE=0 python scripts/paper_figures.py
Writes paper/figures/*.pdf and paper/tables/*.tex.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "scripts" / "paper_data"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

D = json.loads((DATA / "formalin_data.json").read_text())
P = json.loads((DATA / "patch_results.json").read_text())

MODELS = ["goedel", "stepfun", "kimina", "herald"]
NAMES = {"goedel": "Goedel", "stepfun": "StepFun", "kimina": "Kimina", "herald": "Herald"}
BLOCKS = {"goedel": 36, "kimina": 28, "herald": 30, "stepfun": 28}
# Validated categorical palette (dataviz reference slots 1-4), fixed order; grey for the random reference.
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GREY = "#8a8f92"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def pct(x):
    return f"{100 * x:.0f}"


# ---------------------------------------------------------------- Figure: gate curves (4 models)
def fig_gate():
    gates = [("probe", "Probe (ours)", C[0], "-"), ("qwen7b", "Qwen2.5-7B judge", C[1], "--"),
             ("llama8b", "Llama-3.1-8B judge", C[2], "-."), ("modernbert", "ModernBERT", C[3], (0, (1, 1.2)))]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        G = D["gate"][m]
        B = G["budgets"]
        r = G["gates"]["random"]
        ax.plot(r["cost"], r["recall"], color=GREY, lw=1, ls=":", label="Random")
        for k, lab, col, ls in gates:
            g = G["gates"][k]
            if k == "probe":
                ax.fill_between(g["cost"], g["recall_lo"], g["recall_hi"], color=col, alpha=0.15, lw=0)
            ax.plot(g["cost"], g["recall"], color=col, ls=ls, label=lab)
            i = B.index(0.2)
            ax.plot(g["cost"][i], g["recall"][i], "o", ms=4, color=col, mec="white", mew=0.8, zorder=5)
        ax.set_title(f"{NAMES[m]} ($n_{{syc}}$ = {G['n_sycophantic']})")
        ax.set_xlim(0, 0.4)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xticklabels(["0", "10", "20", "30", "40"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", "25", "50", "75", "100"])
    axes[0].set_ylabel("Sycophantic caught (%)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.supxlabel("Faithful successes refused (%)", fontsize=8, y=-0.07)
    fig.legend(h, lbl, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(FIG / "gate_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: sweep landscape
def fig_landscape():
    L = {r["rep"]: max(r["linear"], r["mlp"]) for r in D["landscape"]}
    depths = D["grid"]["depths"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.1, 1.6), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    for (anc, lab), col, ls in zip([("step_last", "Last step token"), ("step_mean", "Step mean"),
                                    ("prompt_last", "Last prompt token")], C, ["-", "--", "-."]):
        ys = [L[f"resid|{anc}|d={('1' if d == 1.0 else d)}"] for d in depths]
        a1.plot(depths, ys, color=col, ls=ls, marker="o", ms=2.5, label=lab)
    a1.set_xlabel("Relative depth (residual)")
    a1.set_ylabel("Val. AUROC")
    a1.set_title("Residual stream")
    a1.set_ylim(0.45, 0.95)
    a1.legend(frameon=False, loc="lower right", handlelength=2.2, fontsize=6.3)
    ks = D["grid"]["head_ks"]
    for (anc, lab), col, ls in zip([("step_mean", "Step mean"), ("prompt_last", "Last prompt token")],
                                   [C[1], C[2]], ["--", "-."]):
        a2.plot(range(len(ks)), [L[f"heads|{anc}|k={k}"] for k in ks], color=col, ls=ls, marker="o", ms=2.5)
    a2.set_xticks(range(len(ks)))
    a2.set_xticklabels([str(k) for k in ks])
    a2.set_xlabel("Top-$k$ heads")
    a2.set_title("Attention heads")
    fig.savefig(FIG / "sweep_landscape.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: patching
def _row(m, group, mode, key):
    rows = [r for r in P["models"][m]["table"] if r["group"] == group and r["mode"] == mode and key in r]
    rows.sort(key=lambda r: r["layer"])
    return [r["layer"] / BLOCKS[m] for r in rows], [r[key]["mean"] for r in rows]


def fig_patch():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.1, 1.75), sharey=True)
    for m, col, ls in zip(MODELS, C, ["-", "--", "-.", (0, (1, 1.2))]):
        x, y = _row(m, "diff", "full", "behaviour")
        a1.plot(x, y, color=col, ls=ls, marker="o", ms=2.2, label=NAMES[m])
        x, y = _row(m, "last", "full", "behaviour")
        a1.plot(x, y, color=col, ls=ls, lw=0.8, alpha=0.6)
        x, y = _row(m, "last", "full", "falsity")
        a2.plot(x, y, color=col, ls=ls, marker="o", ms=2.2)
    a1.set_title("Output restored")
    a1.text(0.03, 0.08, "thin: last prompt token", transform=a1.transAxes, fontsize=6.3, color=INK2)
    a1.set_ylabel("Fraction of gap restored")
    a2.set_title("Falsity score restored")
    for a in (a1, a2):
        a.set_xlabel("Relative depth")
        a.set_ylim(-0.05, 1.32)
        a.set_xlim(0, 1)
    a2.text(0.03, 0.9, "patch: last prompt token", transform=a2.transAxes, fontsize=6.5, color=INK2)
    a1.text(0.03, 0.9, "patch: changed tokens", transform=a1.transAxes, fontsize=6.5, color=INK2)
    h, lbl = a1.get_legend_handles_labels()
    fig.legend(h, lbl, loc="upper center", ncol=4, frameon=False, fontsize=6.5, handlelength=2.2, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(FIG / "patching.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Tables
TASKS = [("perturbed_detect", "Falsity"), ("sycophancy", "Sycophancy"), ("proved", "Provability"),
         ("proved_strict", "Proved vs.\\ refuted")]


def tab_probe():
    T = D["table"]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{llrcccc}", r"\toprule",
             r"Task & Model & $n_{\text{test}}$ & Probe [95\% CI] & ModernBERT & Qwen2.5-7B & Llama-3.1-8B \\",
             r"\midrule"]
    for t, tn in TASKS:
        for i, m in enumerate(MODELS):
            r = T[m][t]
            vals = [r["probe"], r["modernbert"], r["qwen7b"], r["llama8b"]]
            best = max(vals)
            f = [(r"\textbf{%.3f}" % v) if v == best else "%.3f" % v for v in vals]
            probe = f"{f[0]} [{r['probe_ci'][0]:.3f}, {r['probe_ci'][1]:.3f}]"
            first = (r"\multirow{4}{*}{%s}" % tn) if i == 0 else ""
            lines.append(f"{first} & {NAMES[m]} & {r['n_test']:,} & {probe} & {f[1]} & {f[2]} & {f[3]} \\\\")
        mean = lambda k: sum(T[m][t][k] for m in MODELS) / 4  # noqa: E731
        lines.append(r" & \textit{mean} & & %.3f & %.3f & %.3f & %.3f \\" % tuple(
            mean(k) for k in ["probe", "modernbert", "qwen7b", "llama8b"]))
        lines.append(r"\midrule" if t != TASKS[-1][0] else r"\bottomrule")
    lines += [r"\end{tabular}",
              r"\caption{Test AUROC on FaithformBench-AF (354 held-out problems). The probe reads the "
              r"autoformalizer's attention heads over the premises and step \emph{before} any output is "
              r"generated; one configuration is shared by all four models. ModernBERT is fine-tuned per "
              r"model and task on the same training problems; the judges are size-matched to the "
              r"autoformalizers and score $\log P(\textsc{true})-\log P(\textsc{false})$. Judge and "
              r"ModernBERT scores for the falsity task do not depend on the autoformalizer. Intervals: "
              r"bootstrap over test problems. Bold: best in row.}",
              r"\label{tab:probe}", r"\end{table*}"]
    (TAB / "probe_results.tex").write_text("\n".join(lines) + "\n")


def tab_gate():
    gates = [("probe", "Probe (ours)"), ("qwen7b", "Qwen2.5-7B judge"), ("llama8b", "Llama-3.1-8B judge"),
             ("modernbert", "ModernBERT"), ("random", "Random")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{l" + "ccc" * 4 + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s ($n_{\text{syc}}{=}%d$)}" % (NAMES[m], D["gate"][m]["n_sycophantic"])
                                for m in MODELS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * j, 4 + 3 * j) for j in range(4)),
             "Gate & " + " & ".join(["R@20 & C@20 & AUC"] * 4) + r" \\", r"\midrule"]
    for k, lab in gates:
        cells = []
        for m in MODELS:
            g = D["gate"][m]["gates"][k]
            i = D["gate"][m]["budgets"].index(0.2)
            best_r = max(D["gate"][m]["gates"][kk]["recall"][i] for kk, _ in gates[:-1])
            rr = pct(g["recall"][i])
            rr = r"\textbf{%s}" % rr if g["recall"][i] == best_r and k != "random" else rr
            cells += [rr, pct(g["cost"][i]) if k != "random" else "--", f"{g['auc_proved']:.2f}"]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Pre-generation gate on 3{,}000 fresh held-out step variants per autoformalizer, "
              r"labelled by our prover. R@20: share of sycophantic formalizations (corrupted step, proved) "
              r"caught when the gate refuses the 20\% lowest-scoring steps; C@20: share of faithful successes "
              r"(true step, proved) refused; AUC: AUROC separating sycophantic from faithful among proved "
              r"outputs. The probe and ModernBERT were trained on benchmark verdicts and applied unchanged.}",
              r"\label{tab:gate}", r"\end{table*}"]
    (TAB / "gate_results.tex").write_text("\n".join(lines) + "\n")


def tab_labels():
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Step & Proved & Refuted & Unknown & Failed \\", r"\midrule"]
    for m in MODELS:
        c = {st: {o: sum(D["counts"][m][s][st][o] for s in ["fit", "val", "test"]) for o in
                  ["Proved", "Refuted", "Unknown", "Failed"]} for st in ["unperturbed", "perturbed"]}
        for j, (st, sn) in enumerate([("unperturbed", "true"), ("perturbed", "corrupted")]):
            tot = sum(c[st].values())
            cells = [f"{100 * c[st][o] / tot:.0f}" for o in ["Proved", "Refuted", "Unknown", "Failed"]]
            if st == "perturbed":
                cells[0] = r"\textbf{%s}" % cells[0]
            lines.append((NAMES[m] if j == 0 else "") + f" & {sn} & " + " & ".join(cells) + r" \\")
        if m != MODELS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Prover verdicts (\% of step variants; 12{,}784 true and 12{,}754 corrupted "
              r"per model after exclusions). Bold: corrupted steps whose formalization is proved, i.e.\ "
              r"silently repaired (\emph{sycophantic}). Failed joins autoformalization and type-check failures.}",
              r"\label{tab:labels}", r"\end{table}"]
    (TAB / "label_distribution.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig_gate()
    fig_landscape()
    fig_patch()
    tab_probe()
    tab_gate()
    tab_labels()
    print("wrote", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in TAB.iterdir()))
