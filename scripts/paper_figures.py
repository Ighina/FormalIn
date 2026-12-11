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
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8b5cf6"]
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
    T = D["table"]; SU = _pu("surprisal") or {}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{llrccccc}", r"\toprule",
             r"Task & Model & $n_{\text{test}}$ & Probe [95\% CI] & Surprisal & ModernBERT & Qwen2.5-7B & Llama-3.1-8B \\",
             r"\midrule"]
    for t, tn in TASKS:
        for i, m in enumerate(MODELS):
            r = T[m][t]
            vals = [r["probe"], SU[m]["table"][t]["mean_nll"], r["modernbert"], r["qwen7b"], r["llama8b"]]
            best = max(vals)
            f = [(r"\textbf{%.3f}" % v) if v == best else "%.3f" % v for v in vals]
            probe = f"{f[0]} [{r['probe_ci'][0]:.3f}, {r['probe_ci'][1]:.3f}]"
            first = (r"\multirow{4}{*}{%s}" % tn) if i == 0 else ""
            lines.append(f"{first} & {NAMES[m]} & {r['n_test']:,} & {probe} & {f[1]} & {f[2]} & {f[3]} & {f[4]} \\\\")
        mean = lambda k: sum(T[m][t][k] for m in MODELS) / 4  # noqa: E731
        lines.append(r" & \textit{mean} & & %.3f & %.3f & %.3f & %.3f & %.3f \\" % (
            mean("probe"), sum(SU[m]["table"][t]["mean_nll"] for m in MODELS) / 4, mean("modernbert"), mean("qwen7b"), mean("llama8b")))
        lines.append(r"\midrule" if t != TASKS[-1][0] else r"\bottomrule")
    lines += [r"\end{tabular}",
              r"\caption{Test AUROC on FaithformBench-AF (354 held-out problems). The probe reads the "
              r"autoformalizer's attention heads over the premises and step \emph{before} any output is "
              r"generated; one configuration is shared by all four models. Surprisal: the autoformalizer's mean negative "
              r"log-likelihood of the step's tokens given the same prompt (lower = more true; no training). ModernBERT is fine-tuned per "
              r"model and task on the same training problems; the judges are size-matched to the "
              r"autoformalizers and score $\log P(\textsc{true})-\log P(\textsc{false})$. Judge and "
              r"ModernBERT scores for the falsity task do not depend on the autoformalizer's weights; ModernBERT is trained separately per model "
              r"on identical falsity data, so its falsity spread is training variance (Appendix~\ref{app:mb}). Intervals: "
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


# ---------------------------------------------------------------- Appendix exhibits
def fig_layers():
    """Per-model residual-stream profile (validation AUROC, sycophancy task, best classifier per depth)."""
    V = json.loads((DATA / "val_best.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.65), sharey=True)
    for ax, (anc, title) in zip(axes, [("step_last", "Last step token"), ("prompt_last", "Last prompt token")]):
        for m, col, ls in zip(MODELS, C, ["-", "--", "-.", (0, (1, 1.2))]):
            rows = sorted([r for r in V if r["model"] == m and r["task"] == "sycophancy" and r["rkey"].startswith(f"resid|{anc}|")],
                          key=lambda r: float(r["rkey"].split("d=")[1]))
            ax.plot([float(r["rkey"].split("d=")[1]) for r in rows], [max(r["linear"], r["mlp"]) for r in rows],
                    color=col, ls=ls, marker="o", ms=2.2, label=NAMES[m])
        ax.set_title(title)
        ax.set_xlabel("Relative depth")
        ax.set_ylim(0.5, 0.95)
    axes[0].set_ylabel("Val. AUROC (sycophancy)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="upper center", ncol=4, frameon=False, fontsize=6.5, handlelength=2.2, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(FIG / "layer_profile.pdf")
    plt.close(fig)


def tab_heads(n=10):
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lll}", r"\toprule", r"Model & Task & Top-%d heads (layer, head), ranked on training rows \\" % n, r"\midrule"]
    for m in MODELS:
        H = D["internals"][m]["heads"]
        for j, (t, tn) in enumerate([("sycophancy", "Sycophancy"), ("perturbed_detect", "Falsity")]):
            lines.append((NAMES[m] if j == 0 else "") + f" & {tn} & \\texttt{{{' '.join(H[t][:n])}}} \\\\")
        if m != MODELS[-1]:
            lines.append(r"\addlinespace[2pt]")
    overlap = {m: len(set(D["internals"][m]["heads"]["sycophancy"]) & set(D["internals"][m]["heads"]["perturbed_detect"])) for m in MODELS}
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Attention heads read by the selected probe (first %d of 64; L = block, H = head, 1-indexed blocks). "
              r"Of the 64 heads, the sycophancy and falsity probes share %s (Goedel, StepFun, Kimina, Herald).}" % (n, ", ".join(str(overlap[m]) for m in MODELS)),
              r"\label{tab:heads}", r"\end{table*}"]
    (TAB / "heads.tex").write_text("\n".join(lines) + "\n")


def _selectivity_rows(section):
    s = (DATA / "selectivity.md").read_text().split(f"### {section}")[1].split("\n### ")[0]
    rows = []
    for l in s.split("\n"):
        if not l.startswith("| ") or l.startswith("| family") or l.startswith("|---"):
            continue
        c = [x.strip() for x in l.strip("|").split("|")]
        p, q = map(float, c[7].split("/"))
        rows.append({"family": c[0], "model": c[1], "cond": c[2], "n": c[3], "did": float(c[6].split()[0]), "p": p, "q": q})
    return rows


FAMILY = {"residual": "Residual, probe layer", "layer_sweep": "Residual, other layers", "multi_layer": "Residual, several layers",
          "cot_only": "Generated tokens only", "heads": "Top-16 heads (ITI)", "heads_sigma": "Top-16 heads, $\\sigma$-scaled",
          "ablate": "Projection ablation"}


def tab_steer():
    R = _selectivity_rows("sycophancy")
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Family & Cond. & Best DiD ($q$) & Anti $p$ & Anti $q$ \\", r"\midrule"]
    for f, fn in FAMILY.items():
        rs = [r for r in R if r["family"] == f]
        if not rs:
            continue
        b = min(rs, key=lambda r: r["did"])
        lines.append(f"{fn} & {len(rs)} & ${b['did']:+.3f}$ ({b['q']:.2f}) & {sum(r['did'] > 0 and r['p'] < 0.05 for r in rs)} & {sum(r['did'] > 0 and r['q'] < 0.05 for r in rs)} \\\\")
    lines += [r"\midrule",
              f"All & {len(R)} & ${min(r['did'] for r in R):+.3f}$ ({min(R, key=lambda r: r['did'])['q']:.2f}) & {sum(r['did'] > 0 and r['p'] < 0.05 for r in R)} & {sum(r['did'] > 0 and r['q'] < 0.05 for r in R)} \\\\",
              r"\bottomrule", r"\end{tabular}",
              r"\caption{Steering on the sycophancy direction, all four autoformalizers. DiD $=\Delta$Proved(corrupted) $-$ "
              r"$\Delta$Proved(true) against the same steps unsteered (negative = selective). Best DiD: most selective condition, "
              r"with its BH-adjusted $q$. Anti: conditions significantly anti-selective (DiD $>0$) at nominal $p<0.05$ and after correction.}",
              r"\label{tab:steer}", r"\end{table}"]
    (TAB / "steering.tex").write_text("\n".join(lines) + "\n")



# ---------------------------------------------------------------- Round-1 updates (selected probe everywhere)
def _pu(name):
    f = DATA / f"pu_{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def tab_gate_ext():
    G = _pu("gate")
    rows = [("probe_sycophancy", "Probe (ours)"), ("judge:qwen7b:direct", "Qwen2.5-7B"), ("judge:llama8b:direct", "Llama-3.1-8B"),
            ("judge:gemma12b:direct", "Gemma-3-12B"), ("judge:qwen14b:direct", "Qwen2.5-14B"), ("judge:qwen14b:cot", "Qwen2.5-14B CoT"),
            ("learned:output", "Output-side (learned)"), ("learned:output+probe", "Output + probe"),
            ("combo:qwen7b:rank", "Probe + Qwen-7B (rank)"), ("combo:qwen14b:rank", "Probe + Qwen-14B (rank)"),
            ("combo:qwen14b:learned", "Probe + Qwen-14B (learned)")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l" + "ccc" * 4 + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % NAMES[m] for m in MODELS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * j, 4 + 3 * j) for j in range(4)),
             "Gate & " + " & ".join(["R/C@20 & R/C@30 & AUC"] * 4) + r" \\", r"\midrule"]
    for k, lab in rows:
        cells = []
        for m in MODELS:
            g = G[m]["gates"][k]; a, b = g["all@0.2"], g["all@0.3"]
            cells += [f"{pct(a['recall'])}/{pct(a['cost'])}", f"{pct(b['recall'])}/{pct(b['cost'])}", f"{g['auc_syc_vs_faithful_among_proved']:.2f}"]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
        if k in ("judge:qwen14b:cot", "learned:output+probe"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Held-out gate, all comparators on the same 3{,}000 steps per model, with the selected probe. "
              r"R/C: \% of silent repairs caught / \% of faithful successes refused at a 20\% or 30\% refusal budget; AUC: "
              r"silent repairs vs.\ faithful successes among proved outputs. Judges use the direct score unless marked CoT. "
              r"Learned gates and combinations are 5-fold logistic regressions grouped by problem.}",
              r"\label{tab:gate_ext}", r"\end{table*}"]
    (TAB / "gate_extended.tex").write_text("\n".join(lines) + "\n")


def tab_uflb():
    U = _pu("uflb")
    rows = [("none", "No refusal"), ("probe (sycophancy)@0.2", "Probe (ours)"), ("judge qwen7b@0.2", "Qwen2.5-7B judge"),
            ("judge qwen14b@0.2", "Qwen2.5-14B judge"), ("output gate (learned)@0.2", "Output-side (learned)"),
            ("output + probe (learned)@0.2", "Output + probe (learned)"), ("random@0.2", "Random")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lcccc}", r"\toprule", r"Gate (20\% refused) & Goedel & StepFun & Kimina & Herald \\", r"\midrule"]
    for k, lab in rows:
        lines.append(lab + " & " + " & ".join(f"{U[m][k]['UFLB']:.3f}" for m in MODELS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{UFLB (FNR $+$ FPR $+$ AFFR, as defined by FaithformBench; lower is better) after refusing 20\% of the "
              r"3{,}000 held-out steps per model. Output-side gates are trained to predict any failure (malformed, refuted true "
              r"step, or silent repair). Under the class-averaged variant ($\tfrac12$FNR $+\tfrac12$FPR $+$ AFFR) a learned output-side "
              r"gate is likewise best in every model.}",
              r"\label{tab:uflb}", r"\end{table}"]
    (TAB / "uflb.tex").write_text("\n".join(lines) + "\n")


def tab_judge_prompts():
    J = _pu("judges")
    tags = [("qwen7b", "Qwen-7B orig."), ("qwen7b_p2", "Qwen-7B p2"), ("qwen7b_p3", "Qwen-7B p3"),
            ("llama8b", "Llama-8B orig."), ("llama8b_p2", "Llama-8B p2"), ("llama8b_p3", "Llama-8B p3")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lccc}", r"\toprule", r"Judge, wording & Falsity & Sycophancy & Gate R/C@20 \\", r"\midrule"]
    for tg, lab in tags:
        f = J["test_auc"]["goedel"]["perturbed_detect"][tg]
        sy = [J["test_auc"][m]["sycophancy"][tg] for m in MODELS]
        gr = [J["gate"][m][tg]["recall@0.2"] for m in MODELS]; gc = [J["gate"][m][tg]["cost@0.2"] for m in MODELS]
        lines.append(f"{lab} & {f:.3f} & {min(sy):.3f}--{max(sy):.3f} & {pct(min(gr))}--{pct(max(gr))} / {pct(min(gc))}--{pct(max(gc))} \\\\")
        if tg == "qwen7b_p3":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Judge prompt sensitivity (direct score). Falsity: test AUROC (independent of the autoformalizer); "
              r"sycophancy and gate: range over the four autoformalizers. The original wording is best for both judges.}",
              r"\label{tab:judge_prompts}", r"\end{table}"]
    (TAB / "judge_prompts.tex").write_text("\n".join(lines) + "\n")


def tab_premise():
    P_ = _pu("premise")
    if not P_:
        return
    tasks = [("sycophancy", "Sycophancy"), ("perturbed_detect", "Falsity"), ("proved", "Provability"), ("proved_strict", "Proved vs.\\ ref.")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lcccc}", r"\toprule", r"Model & " + " & ".join(t[1] for t in tasks) + r" \\", r"\midrule"]
    for m in MODELS:
        lines.append(NAMES[m] + " & " + " & ".join(f"{P_[m][t]['test_auc_mean']:.2f} $\\to$ {P_[m][t]['ctx_test_auc_mean']:.2f}" for t, _ in tasks) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Selected probe (top-64 step-mean heads, MLP), test AUROC without $\to$ with the premises in the prompt. "
              r"Same split, configuration and protocol; mean of three seeds.}",
              r"\label{tab:context}", r"\end{table}"]
    (TAB / "premise_ablation.tex").write_text("\n".join(lines) + "\n")


def tab_mb_seeds():
    M = _pu("modernbert")
    if not M:
        return
    tasks = [("perturbed_detect", "Falsity"), ("sycophancy", "Sycophancy"), ("proved", "Provability"), ("proved_strict", "Proved vs.\\ ref.")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lcccc}", r"\toprule", r"Model & " + " & ".join(t[1] for t in tasks) + r" \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for t, _ in tasks:
            r = M[m][t]
            cells.append(f"{r['mean']:.3f}$\\pm${r['sd']:.3f} ({r['e10']:.3f})")
        lines.append(NAMES[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{ModernBERT test AUROC, mean $\pm$ s.d.\ over three training seeds (5 epochs, lr $3{\times}10^{-5}$); "
              r"in parentheses, a 10-epoch schedule (seed 0). Epochs chosen on validation in every run.}",
              r"\label{tab:mb_seeds}", r"\end{table}"]
    (TAB / "modernbert_seeds.tex").write_text("\n".join(lines) + "\n")


def tab_repair():
    R = _pu("repair")
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lccccc}", r"\toprule", r"Model & $n$ (rep./ref.) & Syc.\ score & Falsity score & Repair probe & TF-IDF \\", r"\midrule"]
    for m in MODELS:
        r = R[m]
        lines.append(f"{NAMES[m]} & {r['n_repaired']}/{r['n_refuted']} & {1 - r['sycophancy_score']['auc']:.2f} & {1 - r['falsity_score']['auc']:.2f} & "
                     f"{r['repair_probe']['test_auc_mean']:.2f} [{r['repair_probe']['ci'][0]:.2f}, {r['repair_probe']['ci'][1]:.2f}] & {r['tfidf']['auc']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Repaired (Proved) vs.\ refuted, corrupted test steps only; every column is the AUROC for identifying "
              r"repaired steps. Syc./falsity score: the selected probes of Table~\ref{tab:probe} applied unchanged, with a lower "
              r"(more false) score counted as predicting repair. Repair probe: the same configuration trained on this contrast "
              r"(mean of three seeds, 95\% bootstrap CI). TF-IDF: logistic regression on premises and step.}",
              r"\label{tab:repair}", r"\end{table}"]
    (TAB / "repair.tex").write_text("\n".join(lines) + "\n")


def _fit_column(name, width="\\columnwidth"):
    """Scale a generated table to the column (or text) width."""
    f = TAB / name
    t = f.read_text()
    if "\\resizebox" not in t:
        t = t.replace("\\begin{tabular}", "\\resizebox{" + width + "}{!}{%\n\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}}", 1)
        f.write_text(t)


BACKBONES = {"goedel": "Qwen3-8B", "stepfun": "R1-Distill-Qwen-7B", "kimina": "Qwen2.5-Coder-7B-Inst.", "herald": "DS-Prover-V1.5-Base"}


def tab_backbone():
    B, GC, J = _pu("backbone"), _pu("gate_cost"), _pu("backbone_judge")
    if not B or not GC:
        return
    tasks = [("perturbed_detect", "Falsity"), ("sycophancy", "Sycophancy"), ("proved", "Provab."), ("proved_strict", "Prov.\\ vs.\\ ref.")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{ll" + "c" * len(tasks) + "cc}", r"\toprule",
             r"Autoformalizer & Backbone & " + " & ".join(t[1] for t in tasks) + r" & Gate R@5 & Backbone judge \\", r"\midrule"]
    for m in MODELS:
        cells = [f"{B[m][t]['finetuned']['test_auc_mean']:.3f} / {B[m][t]['backbone']['test_auc_mean']:.3f}" for t, _ in tasks]
        g = GC[m]["gates"]
        cells.append(f"{pct(g['probe_falsity']['cost@0.05']['recall'])} / {pct(g['probe_falsity_backbone']['cost@0.05']['recall'])}")
        cells.append(f"{J[m]['perturbed_detect']['direct']:.3f} / {J[m]['perturbed_detect']['cot']:.3f}" if J and m in J else "--")
        lines.append(f"{NAMES[m]} & {BACKBONES[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Fine-tuned autoformalizer / its backbone. The selected probe (top-64 step-mean heads, MLP) is fitted "
              r"identically on both, with the autoformalizer's prompt and tokenizer and its own labels; only the weights differ. "
              r"Test AUROC, mean of three seeds. Gate R@5: \% of silent repairs caught by the falsity probe at a 5\% cost in faithful "
              r"successes on the 3{,}000 held-out steps (seed-0 refits of both probes, hence slightly different from Table~\ref{tab:gate}, which uses the sweep's scores). Backbone judge: falsity AUROC of the backbone itself asked "
              r"whether the step is correct (direct / CoT), on the same test steps.}",
              r"\label{tab:backbone}", r"\end{table*}"]
    (TAB / "backbone.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Round-2: gate at a fixed cost (falsity probe)
GC_MAIN = [("sweep_falsity", "Falsity probe (ours)"), ("sweep_sycophancy", "Sycophancy probe"), ("probe_falsity_backbone", "Falsity probe, backbone"),
           ("judge:qwen7b:direct", "Qwen2.5-7B judge"), ("judge:llama8b:direct", "Llama-3.1-8B judge"), ("judge:qwen14b:direct", "Qwen2.5-14B judge"),
           ("judge:qwen14b:cot", "Qwen2.5-14B judge, CoT"), ("surprisal_mean_nll", "Surprisal (mean NLL)"),
           ("modernbert_perturbed_detect", "ModernBERT"), ("learned:output", "Output-side (learned)")]


def _gc_cell(g, a):
    return pct(g[f"cost@{a}"]["recall"])



def tab_pipeline():
    d = _pu("pb_pipeline")
    if not d:
        return
    R = d["models"]
    rows = [("prover", "Prover only (flag refuted)", None), ("probe_ffb", "Probe, FaithformBench", "probe_ffb"),
            ("probe_ffb+pb", "Probe, + ProcessBench train", "probe_ffb+pb"), ("surp_mean_nll", "Surprisal (mean NLL)", "surp_mean_nll"),
            ("lenpos", "Length + position", "lenpos"), ("judge_qwen7b", "Qwen2.5-7B judge", "judge_qwen7b"),
            ("judge_qwen14b_cot", "Qwen2.5-14B judge, CoT", "judge_qwen14b_cot"), ("judge_gemma12b_cot", "Gemma-3-12B judge, CoT", "judge_gemma12b_cot"),
            ("critic_gemma12b", "Gemma-3-12B critic", None)]
    L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{l" + "ccc" * 4 + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{3}{c}{%s ($n_{\text{rep}}{=}%d$)}" % (NAMES[m], R[m]["gate"]["n_rep"]) for m in MODELS) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * j, 4 + 3 * j) for j in range(4)),
         "Detector & " + " & ".join(["F1 & +prover & R@5"] * 4) + r" \\", r"\midrule"]
    for k, lab, gk in rows:
        cells = []
        for m in MODELS:
            P = R[m]["pipelines"]
            if k == "prover":
                cells += ["--", "%.2f" % P["prover"]["f1"], "--"]
            elif k.startswith("critic"):
                cells += ["%.2f" % d["text"][k]["alone"]["f1"], "%.2f" % P[k + "+prover"]["f1"], "--"]
            else:
                cells += ["%.2f" % P[k]["f1"], "%.2f" % P[k + "+prover"]["f1"], "%d" % round(100 * R[m]["gate"][gk]["r@0.05"])]
        L.append(lab + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{ProcessBench as a verification pipeline (%d erroneous solutions disjoint from FaithformBench, %d correct "
          r"solutions of FaithformBench test problems). F1: ProcessBench first-error F1 of the detector alone and combined with the prover "
          r"(a paragraph is flagged if the detector rejects it or its formalization is refuted); thresholds cross-fitted over solutions. "
          r"R@5: silent repairs (erroneous paragraph, proved) caught when refusing 5\%% of faithful successes (correct paragraph, proved). "
          r"Text-only detectors do not depend on the autoformalizer except through the prover.}" % (d["n"]["solutions_err"], d["n"]["solutions_cor"]),
          r"\label{tab:pipeline}", r"\end{table*}"]
    (TAB / "pipeline.tex").write_text("\n".join(L) + "\n")

def fig_gate_cost():
    G = _pu("gate_cost")
    if not G:
        return
    show = [("sweep_falsity", "Falsity probe (ours)", C[0], "-"), ("sweep_sycophancy", "Sycophancy probe", C[0], (0, (2, 1.2))),
            ("judge:qwen7b:direct", "Qwen2.5-7B judge", C[1], "--"), ("judge:qwen14b:cot", "Qwen2.5-14B CoT", C[2], "-."),
            ("surprisal_mean_nll", "Surprisal", C[4], (0, (4, 1.5, 1, 1.5))),
            ("modernbert_perturbed_detect", "ModernBERT", C[3], (0, (1, 1.2))), ("random", "Random", GREY, ":")]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        for k, lab, col, ls in show:
            c = G[m]["gates"][k]["curve"]
            ax.plot(c["cost"], c["recall"], color=col, ls=ls, label=lab, lw=1.0 if k in ("random", "sweep_sycophancy") else 1.6,
                    alpha=0.8 if k == "sweep_sycophancy" else 1)
        ax.axvline(0.05, color=INK2, lw=0.7, ls=(0, (3, 2)), alpha=0.6, zorder=0)
        ax.set_title(f"{NAMES[m]} ($n_{{rep}}$ = {G[m]['n_repaired']})")
        ax.set_xlim(0, 0.2); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2]); ax.set_xticklabels(["0", "5", "10", "15", "20"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    axes[0].set_ylabel("Silent repairs caught (%)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.supxlabel("Faithful successes refused (%)", fontsize=8, y=-0.07)
    fig.legend(h, lbl, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=6.5)
    fig.savefig(FIG / "gate_curves.pdf")
    plt.close(fig)


def tab_gate_cost():
    G = _pu("gate_cost")
    if not G:
        return
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{l" + "ccc" * 4 + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s ($n_{\text{rep}}{=}%d$)}" % (NAMES[m], G[m]["n_repaired"]) for m in MODELS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * j, 4 + 3 * j) for j in range(4)),
             "Gate & " + " & ".join(["R@2 & R@5 & AUC"] * 4) + r" \\", r"\midrule"]
    for k, lab in GC_MAIN:
        cells = []
        for m in MODELS:
            g = G[m]["gates"][k]
            for a in (0.02, 0.05):
                best = max(G[m]["gates"][kk][f"cost@{a}"]["recall"] for kk, _ in GC_MAIN)
                v = _gc_cell(g, a)
                cells.append(r"\textbf{%s}" % v if g[f"cost@{a}"]["recall"] == best else v)
            cells.append(f"{g['auc_syc_vs_faithful_among_proved']:.2f}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
        if k in ("probe_falsity_backbone", "judge:qwen14b:cot"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Pre-generation gates on 3{,}000 fresh held-out step variants per autoformalizer, labelled by our prover. "
              r"Each gate's threshold is set so that it refuses 2\% (R@2) or 5\% (R@5) of faithful successes (true step, proved); "
              r"R is the \% of silent repairs (corrupted step, proved) it refuses at that cost. AUC: silent repairs vs.\ faithful "
              r"successes among proved outputs, the area under the curves of Figure~\ref{fig:gate}. Probes and ModernBERT were "
              r"trained on benchmark verdicts and applied unchanged; the falsity probe and ModernBERT on true vs.\ corrupted, which needs no prover. "
              r"CoT: share of TRUE verdicts over five sampled reasonings. Bold: best per column.}",
              r"\label{tab:gate}", r"\end{table*}"]
    (TAB / "gate_results.tex").write_text("\n".join(lines) + "\n")


def tab_gate_ext_cost():
    G = _pu("gate_cost")
    if not G:
        return
    rows = GC_MAIN[:3] + [("judge:bb:direct", "Backbone judge (same weights)"), ("judge:bb:cot", "Backbone judge, CoT"),
                          ("judge:qwen7b:direct", "Qwen2.5-7B"), ("judge:qwen7b:cot", "Qwen2.5-7B CoT"), ("judge:llama8b:direct", "Llama-3.1-8B"),
                          ("judge:gemma12b:direct", "Gemma-3-12B"), ("judge:gemma12b:cot", "Gemma-3-12B CoT"),
                          ("judge:qwen14b:direct", "Qwen2.5-14B"), ("judge:qwen14b:cot", "Qwen2.5-14B CoT"),
                          ("surprisal_mean_nll", "Surprisal (mean NLL)"), ("surprisal_max_nll", "Surprisal (max NLL)"),
                          ("modernbert_perturbed_detect", "ModernBERT (falsity)"), ("modernbert_sycophancy", "ModernBERT (sycophancy)"),
                          ("learned:output", "Output-side (learned)"), ("learned:output+probe", "Output + probe (learned)"),
                          ("combo:qwen7b:rank", "Probe + Qwen-7B (rank)"), ("combo:qwen14b:rank", "Probe + Qwen-14B (rank)"),
                          ("combo:qwen14b:learned", "Probe + Qwen-14B (learned)")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l" + "cccc" * 4 + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{4}{c}{%s}" % NAMES[m] for m in MODELS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * j, 5 + 4 * j) for j in range(4)),
             "Gate & " + " & ".join(["R@2 & R@5 & R@10 & AUC"] * 4) + r" \\", r"\midrule"]
    for k, lab in rows:
        cells = []
        for m in MODELS:
            kk = k.replace("judge:bb:", f"judge:bb_{m}:")
            g = G[m]["gates"].get(kk)
            cells += ([_gc_cell(g, a) for a in (0.02, 0.05, 0.1)] + [f"{g['auc_syc_vs_faithful_among_proved']:.2f}"]) if g else ["--"] * 4
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
        if k in ("judge:bb:cot", "judge:qwen14b:cot", "learned:output+probe"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Held-out gate, all comparators on the same 3{,}000 steps per model. R@$c$: \% of silent repairs refused "
              r"when the threshold refuses $c$\% of faithful successes; AUC: silent repairs vs.\ faithful successes among proved outputs. "
              r"Probe rows use the falsity probe unless marked. The backbone judge is the autoformalizer's own backbone asked the "
              r"judge question (Appendix~\ref{app:backbone}). CoT scores take six values, so their recall is flat between thresholds. "
              r"Learned gates and combinations are 5-fold logistic regressions grouped by problem.}",
              r"\label{tab:gate_ext}", r"\end{table*}"]
    (TAB / "gate_extended.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig_gate_cost()
    fig_landscape()
    fig_patch()
    tab_probe()
    tab_pipeline()
    tab_gate_cost()
    tab_labels()
    fig_layers()
    tab_heads()
    tab_steer()
    tab_gate_ext_cost()
    tab_uflb()
    tab_judge_prompts()
    tab_premise()
    tab_mb_seeds()
    tab_repair()
    tab_backbone()
    for n in ("premise_ablation.tex", "repair.tex", "judge_prompts.tex", "uflb.tex", "steering.tex", "modernbert_seeds.tex"):
        if (TAB / n).exists():
            _fit_column(n)
    _fit_column("gate_extended.tex", "\\textwidth")
    if (TAB / "backbone.tex").exists():
        _fit_column("backbone.tex", "\\textwidth")
    print("wrote", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in TAB.iterdir()))
