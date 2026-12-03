"""Build the two pages of the Lean-perturbation project from saved results (nothing is recomputed):

    FormalIn2        the clean page: goal, method, taxonomy, setting, AUROC results, next steps
    FormalIn2-Logs   the full record of this project

Usage: PYTHONPATH=.:.. python scripts/build_formalin2.py --config configs/pilot.yaml --out DIR [--logs-url URL] [--running "text;text"]
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
from collections import Counter
from pathlib import Path

from flp.build import load_cfg, rj, root
from flp.taxonomy import CONTROLS, REGISTRY

E = html.escape
MODELS = {"goedel": "Goedel-Formalizer-V2-8B", "kimina": "Kimina-Autoformalizer-7B", "herald": "Herald_translator", "stepfun": "StepFun-Formalizer-7B"}
CSS = """
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Serif:wght@500&display=swap">
<style>
/* Layout: a single reading column, the same family as FormalIn; each section is one exhibit with the settings that produced it. */
:root{
  --bg:#f6f8f8; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#6f6e69; --line:#dcdfe0; --band:#eef1f2; --accent:#0d5c63; --warn:#8a5a00; --warnbg:#fbf3df;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --del:#b3261e; --ins:#1a7f4b;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace; --serif:"IBM Plex Serif",Georgia,serif;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#101415; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#9a9990; --line:#33383a; --band:#202526; --accent:#6fc7cf; --warn:#e9c46a; --warnbg:#2a2412;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --del:#f2867f; --ins:#62c992; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#101415; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#9a9990; --line:#33383a; --band:#202526; --accent:#6fc7cf; --warn:#e9c46a; --warnbg:#2a2412;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --del:#f2867f; --ins:#62c992; color-scheme:dark }
body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.5}
.wrap{max-width:980px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:44px}
h1{font-family:var(--serif);font-weight:500;font-size:clamp(28px,4.5vw,40px);line-height:1.1;margin:0}
h2{font-family:var(--serif);font-weight:500;font-size:23px;margin:0;text-wrap:balance}
h3{font-size:15px;font-weight:600;margin:6px 0 0}
p{margin:0;max-width:72ch}
section,header{display:flex;flex-direction:column;gap:14px}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--ink2);font-size:13.5px}
.tw{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:7px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:0}
th{font-weight:600;font-size:12.5px;color:var(--ink2);background:var(--band)}
td.n,th.n{font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
tr.cat td{background:var(--band);font-weight:600}
code,.lean{font-family:var(--mono);font-size:12.5px}
.lean{display:block;white-space:pre-wrap;overflow-wrap:anywhere;min-width:220px}
del{color:var(--del);text-decoration:line-through} ins{color:var(--ins);text-decoration:none;font-weight:500}
dl{display:grid;grid-template-columns:minmax(120px,max-content) minmax(0,1fr);gap:6px 18px;margin:0;font-size:14px}
dt{color:var(--ink2)} dd{margin:0;min-width:0}
ol,ul{margin:0;padding-left:22px;display:flex;flex-direction:column;gap:8px;max-width:74ch}
.note{border:1px solid var(--line);border-left:3px solid var(--warn);background:var(--warnbg);border-radius:4px;padding:10px 14px;font-size:14px;max-width:74ch}
.chart{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px}
.chart svg{display:block;width:100%;height:auto}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
a{color:var(--accent)}
details summary{cursor:pointer;color:var(--accent);font-size:14px}
pre{margin:0;font-family:var(--mono);font-size:12.5px;white-space:pre-wrap;overflow-wrap:anywhere;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
</style>
"""


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def ci(v):
    c = (v or {}).get("auroc_ci") or [None, None]
    return f"{f3(v.get('auroc'))} <span class='muted'>[{f3(c[0])}, {f3(c[1])}]</span>" if v and v.get("auroc") is not None else "–"


def table(head, rows, num=()):
    N = " class='n'"
    h = "".join(f"<th{N if i in num else ''}>{c}</th>" for i, c in enumerate(head))
    b = ""
    for r in rows:
        if isinstance(r, str):
            b += f"<tr class='cat'><td colspan='{len(head)}'>{r}</td></tr>"
        else:
            b += "<tr>" + "".join(f"<td{N if i in num else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>"
    return f"<div class='tw'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def diff(orig: str, pert: str) -> str:
    """Token-level before/after with the changed span marked."""
    import difflib
    a, b = orig.split(), pert.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(E(" ".join(a[i1:i2])))
        else:
            if i2 > i1:
                out.append(f"<del>{E(' '.join(a[i1:i2]))}</del>")
            if j2 > j1:
                out.append(f"<ins>{E(' '.join(b[j1:j2]))}</ins>")
    return " ".join(out)


def examples(rows):
    """One real example per (taxonomy, subtype): the shortest certified one, else the shortest that compiles."""
    rank = {"primary_unfaithful": 0, "validity_preserving_component_differs": 1, "validity_preserving": 2, "equivalent_control": 0}
    best = {}
    for r in rows:
        if r["taxonomy"] == "ORIG" or r["elaboration_status"] != "success":
            continue
        k = (r["taxonomy"], r["subtype"]); score = (rank.get(r["group"], 5), len(r["lean"]))
        if k not in best or score < best[k][0]:
            best[k] = (score, r)
    strip = lambda s: " ".join(s.replace(":= by sorry", "").replace(":=  by sorry", "").split())
    return {k: (diff(strip(r["original_lean"]), strip(r["lean"])), r["group"]) for k, (_, r) in best.items()}


def chart(sel):
    """Dot plot: three comparisons x four scorers, AUROC with bootstrap intervals (Goedel)."""
    rows = [("Truth-flipping edits vs originals", "B1|final", "B1|lean_only_final", "E_tfidf_lean", "E_modernbert"),
            ("Still-true, meaning-changed edits vs originals", "V1|final", "V1|lean_only_final", "E_tfidf_lean_V1", "E_modernbert_V1"),
            ("Still-true edits vs equivalent rewrites", "V6|final", "V6|lean_only_final", "E_tfidf_lean_V6", "E_modernbert_V6")]
    series = [("Probe on the pair (informal + Lean)", "--s1"), ("Probe on the Lean statement alone", "--s2"), ("TF-IDF of the Lean text", "--s3"), ("ModernBERT, fine-tuned on the text", "--s4")]
    W, left, right, top, rowh = 900, 16, 24, 34, 96
    x0, x1 = left + 8, W - right
    X = lambda v: x0 + (max(min(v, 1.0), 0.5) - 0.5) / 0.5 * (x1 - x0)
    H = top + rowh * len(rows) + 30
    s = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Test AUROC by comparison and scorer'>"]
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        s.append(f"<line x1='{X(t):.1f}' y1='{top - 6}' x2='{X(t):.1f}' y2='{H - 26}' stroke='var(--line)' stroke-width='1'/>")
        s.append(f"<text x='{X(t):.1f}' y='{H - 8}' text-anchor='middle' font-size='12' fill='var(--ink2)' font-family='var(--mono)'>{t:.1f}{' (chance)' if t == 0.5 else ''}</text>")
    for i, (label, *keys) in enumerate(rows):
        y = top + i * rowh
        s.append(f"<text x='{left}' y='{y + 4}' font-size='13.5' font-weight='600' fill='var(--ink)'>{E(label)}</text>")
        for j, (k, (name, col)) in enumerate(zip(keys, series)):
            v = sel.get(k)
            if not v or v.get("auroc") is None:
                continue
            yy = y + 22 + j * 16
            c = v.get("auroc_ci") or [v["auroc"], v["auroc"]]
            s.append(f"<g><title>{E(name)}: AUROC {v['auroc']:.3f} [{c[0]:.3f}, {c[1]:.3f}]</title>"
                     f"<line x1='{X(c[0]):.1f}' y1='{yy}' x2='{X(c[1]):.1f}' y2='{yy}' stroke='var({col})' stroke-width='2' stroke-linecap='round' opacity='.55'/>"
                     f"<circle cx='{X(v['auroc']):.1f}' cy='{yy}' r='5.5' fill='var({col})' stroke='var(--surface)' stroke-width='2'/>"
                     f"<text x='{min(X(c[1]) + 10, W - 52):.1f}' y='{yy + 4}' font-size='12' fill='var(--ink)' font-family='var(--mono)'>{v['auroc']:.2f}</text></g>")
    s.append("</svg>")
    leg = "".join(f"<span><i class='dot' style='background:var({c})'></i>{E(n)}</span>" for n, c in series)
    return f"<div class='chart'>{''.join(s)}</div><div class='legend'>{leg}</div>"


def params_section(R, sel, cfg):
    """Section 3.3: what the probe is, what was swept, what was selected (from results_all_layers.csv)."""
    import pandas as pd
    L = {m: json.loads((R / "activations" / m / "index.json").read_text()) for m in sel}
    df = {m: pd.read_csv(R / "results" / m / "results_all_layers.csv") for m in sel}
    for m in df:
        df[m] = df[m][(df[m].status == "ok") & (df[m].anchor == "final")]
    names = [("A_T1", "T1 only"), ("A_T2", "T2 only"), ("A_T3", "T3 only"), ("A_T4", "T4 only"), ("B1", "all categories, truth-flipping"), ("V1", "still true, meaning changed"),
             ("V6", "still true vs equivalent rewrites"), ("V4", "both kinds together")]
    g, d = sel["goedel"], df["goedel"]
    rows = []
    for k, lab in names:
        v = g.get(f"{k}|final")
        if not v:
            continue
        cs = d[(d.name == k) & (d.layer == v["layer"])].C
        rows.append([f"{E(lab)}", f"{v['layer']} of {L['goedel']['n_layers']}", ", ".join(f"{c:g}" for c in sorted(set(cs))), f3(v["val_auroc"]), f3(v["auroc"])])
    others = [[MODELS[m], f"{L[m]['n_layers']} blocks, width {L[m]['hidden_size']}"] + [f"{sel[m][f'{k}|final']['layer']}" if f"{k}|final" in sel[m] else "–" for k in ("B1", "V1", "V6")] for m in sel]
    # validation AUROC by layer, Goedel
    series = [("B1", "Truth-flipping", "--s1"), ("V1", "Still true, meaning changed", "--s2"), ("V6", "Still true vs rewrites", "--s3")]
    W, H, l, r, t, b = 900, 300, 46, 190, 14, 34
    nl = L["goedel"]["n_layers"]
    X = lambda x: l + x / nl * (W - l - r); Y = lambda y: t + (1.0 - max(min(y, 1.0), 0.5)) / 0.5 * (H - t - b)
    sv = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Validation AUROC by layer, Goedel'>"]
    for yv in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        sv.append(f"<line x1='{l}' y1='{Y(yv):.1f}' x2='{W - r}' y2='{Y(yv):.1f}' stroke='var(--line)' stroke-width='1'/><text x='{l - 8}' y='{Y(yv) + 4:.1f}' text-anchor='end' font-size='12' fill='var(--ink2)' font-family='var(--mono)'>{yv:.1f}</text>")
    for xv in range(0, nl + 1, 6):
        sv.append(f"<text x='{X(xv):.1f}' y='{H - 12}' text-anchor='middle' font-size='12' fill='var(--ink2)' font-family='var(--mono)'>{xv}</text>")
    sv.append(f"<text x='{(l + W - r) / 2:.0f}' y='{H - 0.5}' text-anchor='middle' font-size='12' fill='var(--ink2)'>layer (0 = embeddings)</text>")
    ends = []
    for k, lab, col in series:
        c = d[d.name == k].groupby("layer").val_auroc.mean()
        if c.empty:
            continue
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in c.items())
        sv.append(f"<polyline points='{pts}' fill='none' stroke='var({col})' stroke-width='2' stroke-linejoin='round'/>")
        best = g[f"{k}|final"]["layer"]
        sv.append(f"<g><title>{E(lab)}: selected layer {best}, validation AUROC {c[best]:.3f}</title><circle cx='{X(best):.1f}' cy='{Y(c[best]):.1f}' r='5.5' fill='var({col})' stroke='var(--surface)' stroke-width='2'/></g>")
        ends.append([Y(c.iloc[-1]), lab, col])
    ends.sort()
    for i in range(1, len(ends)):                      # keep the end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for yy, lab, col in ends:
        sv.append(f"<circle cx='{W - r + 12}' cy='{yy:.1f}' r='4' fill='var({col})'/><text x='{W - r + 22}' y='{yy + 4:.1f}' font-size='12.5' fill='var(--ink)'>{E(lab)}</text>")
    sv.append("</svg>")
    Cs = ", ".join(f"{c:g}" for c in cfg["probe"]["C"])
    return f"""
  <h3>3.3 Probe parameters</h3>
  <dl>
    <dt>Features</dt><dd>The residual stream after one transformer block, at the final input token: one vector of width {L['goedel']['hidden_size']} for Goedel, standardised on the training rows. One probe per layer; layers are not combined.</dd>
    <dt>Classifier</dt><dd>Logistic regression with L2 regularisation and class weighting (scikit-learn, L-BFGS, at most 400 iterations; some fits stopped at that cap).</dd>
    <dt>Swept</dt><dd><strong>Layer</strong>: every layer, {L['goedel']['n_layers'] + 1} for Goedel (embeddings and {L['goedel']['n_layers']} blocks). <strong>Regularisation C</strong>: {Cs}. So {(L['goedel']['n_layers'] + 1) * len(cfg['probe']['C'])} fits per experiment for Goedel.</dd>
    <dt>Selection</dt><dd>The layer and C with the highest AUROC on the validation problems, separately for each experiment and each model. The test problems are scored once with that choice.</dd>
    <dt>Seeds</dt><dd>{', '.join(str(x) for x in cfg['probe']['random_seeds'])}. They change only which negatives are subsampled to balance categories in the joint experiments; results are the mean.</dd>
    <dt>Not in this first pass</dt><dd>Attention heads, MLPs and combinations of layers; they are covered by the sweep below. The read position is fixed. Two other read-outs are reported as fixed comparisons, not selected: the mean over the Lean statement's tokens, and the final token when the model sees the Lean statement alone.</dd>
    <dt>Difference from FormalIn</dt><dd>In this first pass each model and experiment has its own layer, which is a more favourable protocol than FormalIn's single shared configuration. The sweep below uses the shared protocol.</dd>
  </dl>
  {table(["Experiment (Goedel)", "Selected layer", "Selected C", "Validation AUROC", "Test AUROC"], rows, num=(1, 2, 3, 4))}
  <div class='chart'>{''.join(sv)}</div>
  <p class="muted">Validation AUROC of the probe at each layer, Goedel; the dot marks the selected layer. At the embeddings the probe is at chance; it reaches 0.7–0.8 in the first third of the network, climbs between layers 12 and 20, and is flat from about layer 20 on, so the exact choice among the later layers matters little.</p>
  {table(["Encoding model", "Size", "Layer: truth-flipping", "Layer: still true", "Layer: still true vs rewrites"], others, num=(2, 3, 4))}
"""



def sweep_block(R, full=False):
    """Outcome of the shared-configuration sweep (flp/sweep.py), if it has been run."""
    p = R / "sweep" / "sweep.json"
    if not p.exists():
        return "", None
    r = json.loads(p.read_text()); sl = r["selected"]; gr = r["grid"]
    if gr["n_configs"] < 100:
        return "", None                                   # a smoke-test run, not the sweep
    def nice(rep, clf):
        a = rep.split("|")
        rp = (f"residual stream at {float(a[1][2:]) * 100:g}% depth" if a[0] == "resid" else "residual streams at " + ", ".join(f"{float(x) * 100:g}%" for x in a[1].split(",")) + " depth, concatenated" if a[0] == "multi"
              else f"top {a[2][2:]} attention heads, " + ("final input token" if a[1] == "final" else "mean over the Lean tokens"))
        c = clf.split("|")
        cl = f"logistic regression, C = {c[1][2:]}" if c[0] == "linear" else f"MLP, {c[1][2:]} hidden units, weight decay {c[2][3:]}, dropout {c[3][3:]}"
        return rp, cl
    rp, cl = nice(sl["rep"], sl["clf"])
    fam_name = {"linear / resid": "Linear, one layer (the probe used so far)", "mlp / resid": "MLP, one layer", "linear / multi": "Linear, several layers", "mlp / multi": "MLP, several layers",
                "linear / heads": "Linear, attention heads", "mlp / heads": "MLP, attention heads"}
    fam_rows = []
    for f in ("linear / resid", "mlp / resid", "linear / multi", "mlp / multi", "linear / heads", "mlp / heads"):
        v = r["families"].get(f)
        if v:
            a, b = nice(v["rep"], v["clf"]); t = v["test_by_task_goedel"]
            fam_rows.append([fam_name[f], f"{E(a)}; {E(b)}", f3(v["mean_val_auroc"]), f3(v["mean_test_auroc"]), f3(t.get("B1")), f3(t.get("V1")), f3(t.get("V6"))])
    mod_rows = [[MODELS[m]] + [ci(t.get(k)) for k in ("B1", "V1", "V6")] for m, t in sl["results"].items()]
    heads = sl["results"]["goedel"]["B1"]["meta"].get("heads", [])
    from collections import Counter as C_
    by_layer = C_(int(h[1:].split("H")[0]) for h in heads)
    h = f"""
  <h3>Sweep: MLP, several layers, attention heads</h3>
  <p>After the linear single-layer probe, a sweep of {gr['n_configs']} configurations, with <strong>one configuration chosen for all four models</strong> by mean validation AUROC over the models and the three comparisons of section 3.4. Test problems were scored once.</p>
  <dl>
    <dt>Selected</dt><dd><strong>{E(rp)}; {E(cl)}</strong>. Mean validation AUROC {sl['mean_val_auroc']:.3f}.</dd>
    <dt>Classifiers tried</dt><dd>Logistic regression (C = {', '.join(f'{c:g}' for c in gr['linear_C'])}); MLP with one hidden layer of 64 or 256 units, weight decay 0.01 or 0.0001, dropout 0 or 0.3, AdamW at 0.001, batch 256, early stopping on validation AUROC.</dd>
    <dt>Representations tried</dt><dd>One layer at {len(gr['depths'])} depths ({', '.join(f'{d * 100:g}%' for d in gr['depths'])}); {len(gr['multi'])} sets of 2–6 layers concatenated; the top {', '.join(str(k) for k in gr['head_k'])} attention heads, read at the final input token or averaged over the Lean tokens.</dd>
    <dt>Choosing heads</dt><dd>On training rows only: each head is scored by how well the projection on its class-mean difference separates a held-aside fifth of the training rows; the best k are concatenated (128 values per head).</dd>
    <dt>Selected heads, Goedel</dt><dd>{len(heads)} heads, all in blocks {min(by_layer)}–{max(by_layer)} of 36; most from blocks {', '.join(str(l) for l, _ in by_layer.most_common(4))}. The strongest single heads: {', '.join(E(x) for x in heads[:8])}.</dd>
    <dt>Seed</dt><dd>One ({gr['seed']}).</dd>
  </dl>
  {table(["Family (best configuration on validation)", "Configuration", "Mean validation AUROC", "Mean test AUROC", "Goedel test: truth-flipping", "still true", "still true vs rewrites"], fam_rows, num=(2, 3, 4, 5, 6))}
  <p class="muted">Attention heads add 0.03–0.04 on validation and test over the residual stream; an MLP adds nothing over a linear classifier on any representation; several layers add about 0.01 over one. Means are over the four models and three comparisons.</p>
  {table(["Selected configuration, test AUROC", "Truth-flipping vs originals", "Still true, meaning changed vs originals", "Still true vs equivalent rewrites"], mod_rows)}
"""
    if full:
        h += "<h3>Every representation in the sweep</h3>" + table(["Representation", "Classifier type", "Best setting", "Mean validation AUROC"],
                                                                 [[E(x["rep"]), x["clf_type"], E(x["best_clf"]), f3(x["mean_val_auroc"])] for x in r["landscape"]], num=(3,))
    return h, sl



def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/pilot.yaml"); ap.add_argument("--out", required=True)
    ap.add_argument("--logs-url", default=""); ap.add_argument("--clean-url", default=""); ap.add_argument("--running", default="")
    a = ap.parse_args()
    cfg = load_cfg(a.config); R = root(cfg); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = json.loads((R / "dataset_stats.json").read_text()); rows = rj(R / "dataset.jsonl")
    sel = {m: json.loads(p.read_text()) for m in MODELS if (p := R / "results" / m / "selected.json").exists()}
    g = sel["goedel"]; ex = examples(rows); G = st["groups"]
    stamp = datetime.date.today().isoformat()
    n_flip, n_vp, n_vpc, n_ctl = G.get("primary_unfaithful", 0), G.get("validity_preserving", 0) + G.get("validity_preserving_component_differs", 0), G.get("validity_preserving_component_differs", 0), G.get("equivalent_control", 0)
    running = [x.strip() for x in a.running.split(";") if x.strip()]

    # ------------------------------------------------------------------ taxonomy table (shared)
    def tax_rows(with_counts):
        out_rows = []
        for c in list(REGISTRY.values()) + [CONTROLS]:
            title = f"{c.id} · {E(c.name)}" + ("" if c.subtypes else " — not implemented yet")
            out_rows.append(title + f" <span class='muted' style='font-weight:400'>· {E(c.description)}</span>")
            for s_ in c.subtypes:
                d, grp = ex.get((c.id, s_.name), ("<span class='muted'>no compiled example in the pilot</span>", ""))
                r = [E(s_.name.replace("_", " ")), E(s_.description), f"<span class='lean'>{d}</span>", "Claude"]
                if with_counts:
                    gs = st["groups_by_subtype"].get(f"{c.id}/{s_.name}", {})
                    r += [gs.get("primary_unfaithful", 0), gs.get("validity_preserving", 0) + gs.get("validity_preserving_component_differs", 0),
                          gs.get("equivalent_control", 0) + gs.get("perturbation_equivalent", 0), gs.get("unresolved", 0) + gs.get("flipping_if_original_true", 0) + gs.get("meaning_differs_validity_unknown", 0), gs.get("failed", 0)]
                out_rows.append(r)
        return out_rows
    tax_head = ["Instance", "What changes", "Example from the pilot (<del>removed</del> <ins>added</ins>)", "Chosen by"]

    # ------------------------------------------------------------------ clean page
    b1 = g["B1|final"]; pc = b1.get("per_category", {})
    swp = sweep_block(R)[1]; sg = swp["results"]["goedel"] if swp else {}
    lop = R / "sweep" / "lean_only_control.json"
    lo_all = json.loads(lop.read_text()) if lop.exists() else {}
    lo = {t: x["lean_only_own_heads"] for t, x in lo_all.get("goedel", {}).items()}
    res_rows = [["Truth-flipping edits vs originals (all categories)", f"{b1['n_test_unfaithful']} / {b1['n_test'] - b1['n_test_unfaithful']}", ci(sg.get("B1")), ci(lo.get("B1")), ci(b1), ci(g.get("B1|lean_only_final")), ci(g.get("E_tfidf_lean")), ci(g.get("E_modernbert"))]]
    for k_, lab in (("V1", "Still-true, meaning-changed edits vs originals"), ("V6", "Still-true edits vs equivalent rewrites")):
        v = g.get(f"{k_}|final")
        if v:
            res_rows.append([lab, f"{v['n_test_unfaithful']} / {v['n_test'] - v['n_test_unfaithful']}", ci(sg.get(k_)), ci(lo.get(k_)), ci(v), ci(g.get(f"{k_}|lean_only_final")), ci(g.get(f"E_tfidf_lean_{k_}")), ci(g.get(f"E_modernbert_{k_}"))])
    cat_rows = [[f"{t} · {E(REGISTRY[t].name)}", g[f"A_{t}|final"]["n_test_unfaithful"], f3(g[f"A_{t}|final"]["auroc"]), f3(pc.get(t)), f3(g.get(f"C1_{t}|final", {}).get("auroc"))] for t in ("T1", "T2", "T3", "T4") if f"A_{t}|final" in g]
    model_rows = [[MODELS[m], f3(s_["B1|final"]["auroc"]), f3(s_.get("V1|final", {}).get("auroc")), f3(s_.get("V6|final", {}).get("auroc"))] for m, s_ in sel.items()]
    logs_link = f"<a href='{a.logs_url}'>FormalIn2-Logs</a>" if a.logs_url else "FormalIn2-Logs"
    clean = f"""<title>FormalIn2</title>{CSS}
<div class="wrap">
<header>
  <div class="eyebrow">FormalIn2 · Lean-side perturbations · pilot · {stamp}</div>
  <h1>FormalIn2</h1>
  <p>A second route to the question FormalIn asks. Settings and results that would go in the main text; the full record, including what went wrong, is in {logs_link}.</p>
  <div class="note"><strong>Provisional.</strong> These are pilot numbers on {st['originals_faithful']} source problems. Much of the signal is the model recognising that the perturbed Lean statement is false or odd in itself: a probe that never sees the informal statement gets most of the way. The comparison that matters is still being built.</div>
</header>

<section>
  <h2>1. Goal</h2>
  <p>The research question is unchanged: <strong>can the internal states of a language model identify an unfaithful autoformalization?</strong> An autoformalization is unfaithful when the Lean statement does not say what the informal statement says, whether or not it can be proved.</p>
  <p>FormalIn approached this from the model's own outputs on corrupted inputs. Here the method is different: start from pairs known to correspond, break the Lean side in controlled, named ways, and ask whether a classifier on the model's internal states can tell.</p>
</section>

<section>
  <h2>2. Method</h2>
  <ol>
    <li><strong>Corresponding pairs.</strong> Take informal statements with a Lean formalization that is known to match. Any autoformalization dataset serves; the pilot uses miniF2F and Lean-Workbook.</li>
    <li><strong>A taxonomy of unfaithful formalization.</strong> Name the kinds of mismatch the probes should learn to recognise (section 3.1).</li>
    <li><strong>Controlled perturbation.</strong> Apply each kind to the syntax tree of the correct Lean statement, producing a synthetic unfaithful formalization of that kind. Lean then certifies that the result compiles and that its meaning really changed; edits that cannot be certified are set aside. <span class="muted">In the pilot the edits are made on a lossless token tree of the statement, not yet on Lean's own syntax tree.</span></li>
    <li><strong>Encoding.</strong> A language model reads the informal statement together with the perturbed Lean statement. The pilot uses specialist fine-tuned autoformalizers (Goedel first); whether a specialist is needed has not been shown.</li>
    <li><strong>Probing.</strong> Read the internal states the model produced and fit a classifier on the training problems to predict that kind of unfaithfulness. Then merge two, several or all kinds, to see what is gained or lost as the classifier is asked for a more general notion of unfaithfulness.</li>
    <li><strong>Testing.</strong> Score held-out problems. Then score state-of-the-art autoformalizers in the wild, which today are agentic systems such as Claude Code or Codex, not specialist models: ask them to formalize hard statements, and when our classifier flags the result, check by hand how often it is right. <span class="muted">The second half has not been run.</span></li>
  </ol>
</section>

<section>
  <h2>3. Experiments</h2>
  <h3>3.1 Taxonomy</h3>
  <p><strong>Source of every entry: Claude.</strong> The seven categories and their example transformations come from the project plan, which was drafted with Claude; the individual instances under each category were chosen by Claude while implementing it. No instance is yet grounded in a cited source or in expert review, so the "chosen by" column has a single value. Checking this against Lean experts is next step B.</p>
  {table(tax_head, tax_rows(False))}
  <p class="muted">Each example is a real perturbation from the pilot, shown without its proof. T1–T3 edit only the conclusion; T4 edits only hypotheses. "EQ" rewrites change the text and keep the meaning; they are controls, not unfaithful examples.</p>

  <h3>3.2 Setting</h3>
  <dl>
    <dt>Encoding model</dt><dd>Goedel-Formalizer-V2-8B (primary). Kimina-Autoformalizer-7B, Herald_translator and StepFun-Formalizer-7B run through the same pipeline.</dd>
    <dt>Data</dt><dd>{st['source_examples']} problems: {', '.join(f'{v} from {k}' for k, v in st['originals_by_dataset'].items())}. {st['originals_faithful']} compile under Lean 4.33 with current Mathlib and are used.</dd>
    <dt>Perturbations</dt><dd>{st['candidates']} candidates from T1–T4 and the equivalent rewrites; up to one per instance and four per category for each problem.</dd>
    <dt>Unfaithful, kind 1</dt><dd><strong>Truth-flipping</strong>: {n_flip} edits with a Lean proof of the original and a Lean proof that the edited statement is false.</dd>
    <dt>Unfaithful, kind 2</dt><dd><strong>Still true, meaning changed</strong>: {n_vp} edits where both statements are proved and neither follows from the other by simple steps; {n_vpc} also have a Lean witness that the edited part differs.</dd>
    <dt>Faithful</dt><dd>The {st['originals_faithful']} original pairs, and {n_ctl} equivalent rewrites proved equivalent in Lean.</dd>
    <dt>Split</dt><dd>70 / 15 / 15 by source problem, stratified by dataset and topic; every variant of a problem stays in its split.</dd>
    <dt>Model input</dt><dd>"Natural language statement: … Lean formalisation: …" as one user turn in the model's chat format. No label or category appears in the input.</dd>
    <dt>Internal state</dt><dd>Residual stream at the final input token, every layer.</dd>
    <dt>Classifier</dt><dd>Logistic regression on standardised activations, one per layer; layer and regularisation chosen on the validation problems.</dd>
    <dt>Baselines</dt><dd>The same probe on the Lean statement alone; TF-IDF of the Lean text; ModernBERT fine-tuned on the informal and Lean text. All on the same rows and split.</dd>
  </dl>

  {params_section(R, sel, cfg)}
  {sweep_block(R)[0]}
  <h3>3.4 Results (test AUROC, Goedel)</h3>
  {chart(g)}
  <p class="muted">Dots are test AUROC; bars are 95% intervals from resampling test problems. Hover a dot for the numbers.</p>
  {table(["Comparison", "Test unfaithful / faithful", "Selected probe: attention heads, pair", "Same, Lean alone", "Linear one-layer probe, pair", "Same, Lean alone", "TF-IDF", "ModernBERT"], res_rows, num=(1,))}
  <p class="muted">The chart shows the linear one-layer probe. The selected probe (top 64 attention heads, linear, shared by the four models) is in the first two columns; its Lean-alone control re-ranks the heads on activations from the Lean statement alone, so it gets the same chance to pick its best heads.</p>
  {table(["Encoding model", "Truth-flipping: pair / Lean alone", "Still true: pair / Lean alone", "Still true vs rewrites: pair / Lean alone"], [[MODELS[m]] + [f"{f3(lo_all[m][t]['pair']['auroc'])} / {f3(lo_all[m][t]['lean_only_own_heads']['auroc'])}" for t in ("B1", "V1", "V6")] for m in lo_all], num=(1, 2, 3)) if lo_all else ""}
  <p>With the selected probe, seeing the informal statement adds 0.04–0.13 AUROC over the Lean statement alone on Goedel and StepFun, most on the still-true class (0.964 against 0.837 on Goedel). For Herald and Kimina against equivalent rewrites the gain is small (0.02–0.05).</p>
  <p>The probe separates both kinds of unfaithful statement from faithful ones, and beats the text baselines in each comparison. The second and third rows contain only true statements, so truth value cannot explain them; the third compares two groups that were both edited. In every row the probe that sees only the Lean statement is not far behind, which is the caveat stated at the top.</p>
  <h3>One probe per category, or one for all?</h3>
  {table(["Category", "Test unfaithful", "Probe trained on this category", "Joint probe, scored on this category", "Probe that never saw this category"], cat_rows, num=(1, 2, 3, 4))}
  <p class="muted">Truth-flipping edits, Goedel. Merging the categories costs little, and a probe trained without a category mostly still detects it; T4 is the exception and has few test examples.</p>
  {table(["Encoding model", "Truth-flipping", "Still true, meaning changed", "Still true vs equivalent rewrites"], model_rows, num=(1, 2, 3))}
</section>

<section>
  <h2>4. Next steps</h2>
  <ul>
    <li><strong>A · Experiments still running.</strong> {' '.join(E(x) + '.' for x in running) if running else 'None at the time of writing.'} More proofs enlarge both unfaithful kinds, most of all the still-true one, which is the small one.</li>
    <li><strong>B · Check the taxonomy against Lean experts.</strong> Every instance was chosen by Claude. Experts should say which kinds occur in real autoformalization, which are missing (T5–T7 are not implemented), and whether the examples are the right ones.</li>
    <li><strong>C · Extend beyond Lean.</strong> Apply the same recipe to other formal languages.</li>
    <li><strong>D · Cross-language experiments (ambitious).</strong> If C works, train on one formal language and test on another, to see whether a single direction for logical faithfulness exists across them.</li>
  </ul>
</section>
</div>
"""
    (out / "formalin2.html").write_text(clean)

    # ------------------------------------------------------------------ logs page
    proofs = json.loads((R / "proofs.json").read_text())
    src = Counter((k.split("|")[-1], "deterministic search" if v["source"] == "ladder" else "DeepSeek-Prover-V2" if v["source"].startswith("deepseek") else "Claude Code") for k, v in proofs.items())
    alog = rj(R / "agentic_log.jsonl"); failed_usage = len(rj(R / "agentic_log_usage_limit_failures.jsonl"))
    ao, ap_ = [r for r in alog if r["key"].endswith("|P")], [r for r in alog if not r["key"].endswith("|P")]
    kinds = ["P", "P'", "neg", "fwd", "bwd", "component", "component_free"]
    kname = {"P": "original proved", "P'": "perturbed proved", "neg": "perturbed refuted", "fwd": "perturbed from original (weak tactics)", "bwd": "original from perturbed (weak tactics)",
             "component": "edited part differs at a point", "component_free": "conclusions differ somewhere"}
    proof_rows = [[kname[k]] + [src.get((k, s_), 0) for s_ in ("deterministic search", "DeepSeek-Prover-V2", "Claude Code")] for k in kinds]
    grp_desc = {"original": "source statement that compiles (faithful)", "primary_unfaithful": "truth-flipping, certified (unfaithful kind 1)",
                "validity_preserving_component_differs": "still true, edited part provably differs (unfaithful kind 2, certified difference)", "validity_preserving": "still true, not interderivable (unfaithful kind 2)",
                "equivalent_control": "equivalent rewrite, proved equivalent (faithful control)", "perturbation_equivalent": "T1–T4 edit that turned out equivalent",
                "flipping_if_original_true": "conclusion differs at a point satisfying the hypotheses; false if the original is a theorem (original unproved)", "meaning_differs_validity_unknown": "hypothesis provably differs; truth of the edited statement open",
                "unresolved": "no certificate", "failed": "does not parse or elaborate"}
    grp_rows = [[E(k), E(grp_desc.get(k, "")), v] for k, v in sorted(G.items(), key=lambda kv: -kv[1])] + [["original", grp_desc["original"], st["originals_faithful"]]]
    exp_names = [("A_T1", "T1 only"), ("A_T2", "T2 only"), ("A_T3", "T3 only"), ("A_T4", "T4 only"), ("B1", "joint T1–T4"), ("B2", "joint, equivalent rewrites added as faithful"),
                 ("C1_T1", "T1 unseen in training"), ("C1_T2", "T2 unseen"), ("C1_T3", "T3 unseen"), ("C1_T4", "T4 unseen"), ("D1", "miniF2F → miniF2F"), ("D2", "Lean-Workbook → Lean-Workbook"),
                 ("D3", "miniF2F → Lean-Workbook"), ("D4", "Lean-Workbook → miniF2F"), ("V1", "still-true edits vs originals"), ("V2", "trained on truth-flipping, tested on still-true"),
                 ("V3", "trained on still-true, tested on truth-flipping"), ("V4", "trained on both kinds, tested on both"), ("V5", "V1, test negatives with a difference certificate only"),
                 ("V6", "still-true edits vs equivalent rewrites")]
    all_rows = []
    for k_, lab in exp_names:
        v0 = g.get(f"{k_}|final")
        if not v0:
            continue
        all_rows.append([f"{k_} · {E(lab)}", f"{v0['n_train_unfaithful']} / {v0['n_train']}", f"{v0['n_test_unfaithful']} / {v0['n_test']}"] + [ci(sel[m].get(f"{k_}|final")) + (f" <span class='muted'>L{sel[m][f'{k_}|final']['layer']}</span>" if f"{k_}|final" in sel[m] else "") for m in sel])
    ctrl_rows = []
    for k_, lab in (("B1|lean_only_final", "B1 on the Lean statement alone"), ("B1|lean_mean", "B1, mean over Lean tokens"), ("V1|lean_only_final", "V1 on the Lean statement alone"), ("V1|lean_mean", "V1, mean over Lean tokens"),
                    ("V4|lean_only_final", "V4 on the Lean statement alone"), ("V6|lean_only_final", "V6 on the Lean statement alone")):
        ctrl_rows.append([lab] + [ci(sel[m].get(k_)) for m in sel])
    text_rows = [[lab, ci(g.get("E_" + k_)), ci(g.get("E_" + k_ + "_V1")), ci(g.get("E_" + k_ + "_V6"))] for k_, lab in (("modernbert", "ModernBERT, informal + Lean text"), ("tfidf_lean", "TF-IDF of the Lean text"), ("surface", "surface statistics (lengths, counts)"))]
    og = b1.get("other_groups", {})
    og_rows = [["originals", "", f"{100 * b1.get('originals_called_unfaithful', 0):.0f}%", "", ""], ["truth-flipping (certified)", b1["n_test_unfaithful"], f"{100 * b1.get('unfaithful_called_unfaithful', 0):.0f}%", "", ""]] + \
        [[E(k), v["n"], f"{100 * v['called_unfaithful']:.0f}%", f3(v["auroc_vs_originals"]), f3(v["auroc_unfaithful_vs_group"])] for k, v in og.items()]
    pk = g.get("V4|final", {}).get("per_kind", {})
    pk_rows = [[E(k.replace("_", " ")), v["n"], f3(v["auroc"]), f"{100 * (v['called_unfaithful'] or 0):.0f}%"] for k, v in pk.items()]
    cost = lambda L: f"{sum(r['cost'] for r in L):.2f}"
    clean_link = f"<a href='{a.clean_url}'>FormalIn2</a>" if a.clean_url else "FormalIn2"
    logs = f"""<title>FormalIn2-Logs</title>{CSS}
<div class="wrap">
<header>
  <div class="eyebrow">FormalIn2-Logs · Lean-side perturbation project · full record · {stamp}</div>
  <h1>FormalIn2-Logs</h1>
  <p>Everything about the Lean-perturbation project so far: decisions, pipeline, every number, what failed and what was fixed. The short version is {clean_link}. This page covers only this project, not the earlier FormalIn work.</p>
</header>

<section>
  <h2>Where things stand</h2>
  <ul>
    <li>Started 2 December 2026 from the plan <code>new_lean_perturbation_version.md</code>. Code, configs, tests and docs are in <code>LeanSteer/new_plan/</code> (package <code>flp</code>); large files under <code>/scratch/users/iacopog/leansteer/new_plan/pilot_v1/</code>.</li>
    <li>Plan milestones M0–M6 have all been run once on the pilot. T1–T4 are implemented; T5–T7 are registered and return <code>not_implemented</code>.</li>
    <li>Pilot: {st['source_examples']} source problems, {st['originals_faithful']} usable, {st['originals_proved']} with a Lean proof of the original; {st['candidates']} candidate perturbations; {n_flip} truth-flipping and {n_vp} still-true unfaithful examples; {n_ctl} equivalent controls.</li>
    <li>Running now: {'; '.join(E(x) for x in running) if running else 'nothing'}.</li>
  </ul>
</section>

<section>
  <h2>Decisions taken</h2>
  <ul>
    <li><strong>What "non-equivalent" means.</strong> The plan asks for a Lean proof of ¬(P ↔ P′). For whole statements this holds exactly when the edit makes a true statement false. So the strict negative set is the truth-flipping edits.</li>
    <li><strong>Second negative class (user decision, 2 December).</strong> Edits that leave the statement true but change what it says are the more valuable target. They are the still-true class: both statements proved, and neither derivable from the other by weak tactics.</li>
    <li><strong>A conclusion edit that keeps the statement true cannot differ where the hypotheses hold.</strong> If both statements are theorems, the two conclusions agree at every point satisfying the hypotheses. A pointwise difference certificate therefore exists only for hypothesis edits, or for conclusions compared without the hypotheses.</li>
    <li><strong>Provers only search.</strong> DeepSeek-Prover-V2 and Claude Code propose proofs; each proof body is attached to our own statement text and compiled, and must use only the three standard axioms. No model judgement is a certificate.</li>
    <li><strong>Goedel is primary;</strong> the other three autoformalizers run through the same code.</li>
    <li><strong>Edits are made on a lossless token tree,</strong> not on Lean's own syntax tree. Lean rejects malformed results; they are kept as failed.</li>
    <li><strong>One recorded notation port:</strong> <code>∑ x in s</code> → <code>∑ x ∈ s</code> for Lean 4.33; the source text is kept. Everything compiles with <code>autoImplicit false</code>.</li>
    <li><strong>Extra control added:</strong> a probe on the Lean statement alone, because in the strict set every negative is false and every positive true.</li>
  </ul>
</section>

<section>
  <h2>Pipeline</h2>
  {table(["Stage", "What it does", "Code"], [
      ["prepare", "load both datasets into one schema, sample deterministically by topic, split by problem 70/15/15", "<code>flp/datasets.py</code>"],
      ["generate", "every generator proposes all its edits; a seeded choice keeps one per instance, four per category", "<code>flp/perturb/</code>"],
      ["elaborate", "compile each candidate; record parse and elaboration failures", "<code>flp/lean.py</code>"],
      ["certify-cheap", "fixed tactic lists and witness grids: prove P, P′, ¬P′; weak interderivability; hypothesis witnesses", "<code>flp/validation.py</code>"],
      ["certify-components", "conclusion differs at a point satisfying the hypotheses, or anywhere", "<code>flp/build.py</code>"],
      ["prover-export / import", "DeepSeek-Prover-V2 on open goals (2 samples, then 8); proofs recompiled", "<code>flp/build.py</code>"],
      ["agentic", "<code>claude -p</code> loop: proof body, compile, feed errors back; up to 4 rounds × 2 attempts", "<code>flp/agentic.py</code>"],
      ["guard", "regex check that a prover did not change the statement or add axioms, definitions, notation", "<code>flp/guard.py</code>"],
      ["finalize", "assemble one certificate per edit, compile all again, assign status, group and label", "<code>flp/build.py</code>"],
      ["extract", "activations at the final input token, mean over Lean tokens, and a Lean-only pass; all layers; cached by hash", "<code>flp/activations.py</code>"],
      ["probe / report", "experiments A–E and V; tables and plots", "<code>flp/probes.py</code>, <code>flp/report.py</code>"]])}
  <pre>cd new_plan && export PYTHONPATH=.:..
python -m pytest -q tests                                   # 44 tests
python -m flp.cli &lt;stage&gt; --config configs/pilot.yaml      # any single stage
bash scripts/run_cpu_stages.sh ; gpuq submit -g 1 -- bash scripts/run_gpu_stages.sh
python scripts/build_formalin2.py --out DIR                 # these two pages</pre>
</section>

<section>
  <h2>Dataset</h2>
  <dl>
    <dt>Sources</dt><dd>miniF2F (488 problems, Hugging Face <code>Tonic/MiniF2F</code>) and Lean-Workbook (split <code>lean_workbook</code>, 57,321 problems, <code>internlm/Lean-Workbook</code>), downloaded 2 December 2026. Lean-Workbook statements were written by a model and are not human-verified.</dd>
    <dt>Sample</dt><dd>100 miniF2F and 400 Lean-Workbook (300 of them among problems that ship a proof), round-robin over topics, seed 42.</dd>
    <dt>Lean</dt><dd>Lean 4.33.1 with Mathlib (shared read-only build). The datasets target Lean 4.8–4.9, which is why {st['source_examples'] - st['originals_faithful']} sampled problems do not compile.</dd>
    <dt>Candidates</dt><dd>{st['candidates']}; parse success {100 * st['parse_success_rate']:.1f}%, elaboration success {100 * st['elaboration_success_rate']:.1f}%.</dd>
  </dl>
  <h3>Groups</h3>
  {table(["Group", "Meaning", "Count"], grp_rows, num=(2,))}
  <h3>Taxonomy, with an example and the outcome of every instance</h3>
  <p class="muted">All instances were chosen by Claude; the categories come from the plan, drafted with Claude.</p>
  {table(tax_head + ["Truth-flipping", "Still true", "Equivalent", "Open", "Failed"], tax_rows(True), num=(4, 5, 6, 7, 8))}
</section>

<section>
  <h2>Certificates and proof search</h2>
  {table(["Certificate", "Content", "Shows"], [
      ["truth_value", "proof of P, proof of ¬P′, and <code>cert : ¬(P ↔ P′)</code>", "the edit flips the truth value"],
      ["both_true", "proofs of P and of P′", "the edit keeps the statement true"],
      ["interderivable", "P and P′ as axioms; each from the other with a fixed list of weak tactics", "same content (used for the equivalent rewrites)"],
      ["component", "a point where the edited hypothesis, or the conclusion under the hypotheses, differs", "the edited part changed"],
      ["component_free", "a point where the two conclusions differ, hypotheses ignored", "the conclusions are different predicates"]])}
  <p>A declaration counts only on positive evidence: Lean lists its axioms, the list is within <code>propext</code>, <code>Classical.choice</code>, <code>Quot.sound</code>, there is no <code>sorryAx</code>, and no error falls inside it.</p>
  <h3>Proofs accepted by Lean, by who found them</h3>
  {table(["Goal", "Deterministic search", "DeepSeek-Prover-V2", "Claude Code"], proof_rows, num=(1, 2, 3))}
  <h3>Claude Code as prover</h3>
  <dl>
    <dt>Originals</dt><dd>{len(ao)} goals attempted, {sum(bool(r['proved']) for r in ao)} proved, {sum(r['calls'] for r in ao)} calls, ${cost(ao)}.</dd>
    <dt>Perturbed</dt><dd>{len(ap_)} goals attempted (prove the statement or its negation), {sum(r['proved'] == 'P' for r in ap_)} proved true, {sum(r['proved'] == 'neg' for r in ap_)} proved false, {sum(r['calls'] for r in ap_)} calls, ${cost(ap_)}.</dd>
    <dt>Lost to the usage limit</dt><dd>{failed_usage} goals returned errors at zero cost when the account's limit was reached on 2 December; they were set aside and retried.</dd>
    <dt>Model</dt><dd>The CLI default (claude-fable-5-2), no tools; the compile-and-retry loop is ours.</dd>
  </dl>
</section>

<section>
  <h2>Probe sweep</h2>
  {sweep_block(R, full=True)[0] or '<p>Not run yet.</p>'}
</section>

<section>
  <h2>All probe experiments</h2>
  <p class="muted">Linear probe at the final input token. Layer (L) and regularisation chosen on validation problems. Test AUROC with 95% intervals over test problems; "unfaithful / all" counts are for Goedel's run.</p>
  {table(["Experiment", "Train unfaithful / all", "Test unfaithful / all"] + [MODELS[m] for m in sel], all_rows)}
  <h3>Read-out controls</h3>
  {table(["Variant"] + [MODELS[m] for m in sel], ctrl_rows)}
  <h3>Text baselines (same rows as B1, V1, V6)</h3>
  {table(["Scorer", "B1 rows", "V1 rows", "V6 rows"], text_rows)}
  <h3>What the joint truth-flipping probe (B1, Goedel) says about the other groups</h3>
  {table(["Test group", "n", "Called unfaithful", "AUROC vs originals", "AUROC truth-flipping vs group"], og_rows, num=(1, 2, 3, 4))}
  {('<h3>Probe trained on both kinds (V4, Goedel), each kind against the test originals</h3>' + table(['Kind', 'n', 'AUROC', 'Flagged'], pk_rows, num=(1, 2, 3))) if pk_rows else ''}
</section>

<section>
  <h2>What went wrong, and what was done</h2>
  <ul>
    <li><strong>Every DeepSeek proof was discarded (found 3 December).</strong> The statement parser took the last top-level <code>:=</code> as the end of the statement; inside a proof, <code>have … := by</code> is also top-level. Proof bodies came back empty and the guard reported "statement changed" for all 6,327 candidates. Fixed, with a regression test; all candidates re-imported.</li>
    <li><strong>The 48 "statement changed" rejections of Claude replies on 2 December</strong> were the same bug, not Claude altering statements.</li>
    <li><strong>Usage limit during the Claude run:</strong> {failed_usage} goals failed at zero cost and were logged as attempted. They were moved to a separate file and retried.</li>
    <li><strong>Trivially provable statements looked "equivalent".</strong> Anything the weak tactics prove alone is derivable from anything. The interderivable certificate now counts for a T1–T4 edit only when neither statement is provable that way.</li>
    <li><strong>Function-typed variables were read as hypotheses</strong> (<code>f : ℕ → ℕ</code> contains an arrow). Fixed in the binder classifier.</li>
    <li><strong>Row keys:</strong> a missing perturbation id became NaN in pandas and broke the join between activations and dataset. Fixed.</li>
    <li><strong>Split rounding</strong> gave 365/74/61; now largest-remainder, 350/75/75.</li>
    <li><strong>Set literals in statements</strong> broke string formatting in the witness generator. Fixed.</li>
  </ul>
</section>

<section>
  <h2>Limits of what the pilot shows</h2>
  <ul>
    <li>A probe on the Lean statement alone reaches most of the pair probe's AUROC in every comparison. The pair adds something, but the main signal is in the statement.</li>
    <li>Synthetic edits can leave statements that look unusual (a negated conclusion, an added hypothesis). The comparison with equivalent rewrites controls for "was edited", not for "looks unusual".</li>
    <li>The still-true class is small and uneven across instances; hypothesis insertion is a large share.</li>
    <li>Many candidates remain without any certificate; coverage depends on proof search.</li>
    <li>Cross-dataset cells and T4 have very few test examples.</li>
    <li>Lean-Workbook's "correct" formalizations are model-written; some originals may be unfaithful themselves.</li>
    <li>No test yet on formalizations produced by a real system.</li>
  </ul>
</section>

<section>
  <h2>Planned: proof of concept on a real pipeline</h2>
  <p>Deferred until the main question has a satisfactory answer. Give an agentic system (Claude Code, Codex) only informal statements and ask it to formalize and prove them; score each (informal, final Lean statement) pair with the probe unchanged; establish ground truth with the Lean-to-Lean equivalence check against hidden references, vacuity checks, and human reading; report how often flags are right at a fixed review budget, against a size-matched judge. Full note: <code>new_plan/docs/NOTE_real_world_proof_of_concept.md</code>.</p>
</section>
</div>
"""
    (out / "formalin2_logs.html").write_text(logs)
    print(json.dumps({"clean": str(out / "formalin2.html"), "logs": str(out / "formalin2_logs.html"), "flip": n_flip, "still_true": n_vp}))


if __name__ == "__main__":
    main()
