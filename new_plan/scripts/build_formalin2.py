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
GENERAL = {"qwen7b_general": "Qwen2.5-7B-Instruct", "llama8b_general": "Llama-3.1-8B-Instruct"}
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
  <p class="muted">{(lambda F: f"Attention heads add {max(F[k]['mean_val_auroc'] for k in F if k.endswith('heads')) - max(F[k]['mean_val_auroc'] for k in F if k.endswith('resid')):.3f} on validation over the residual stream and several layers {max(F[k]['mean_val_auroc'] for k in F if k.endswith('multi')) - max(F[k]['mean_val_auroc'] for k in F if k.endswith('resid')):.3f} over one; the best MLP and the best linear classifier on heads differ by {abs(F.get('mlp / heads', {}).get('mean_val_auroc', 0) - F.get('linear / heads', {}).get('mean_val_auroc', 0)):.3f}.")(r['families'])} Means are over the four models and three comparisons.</p>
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
                d, grp = ex.get((c.id, s_.name), ("<span class='muted'>no compiled example in this run</span>", ""))
                r = [E(s_.name.replace("_", " ")), E(s_.description), f"<span class='lean'>{d}</span>", "Lean expert" if s_.name in ("domain_widening", "premise_conjunct_drop") else "Claude"]
                if with_counts:
                    gs = st["groups_by_subtype"].get(f"{c.id}/{s_.name}", {})
                    r += [gs.get("primary_unfaithful", 0), gs.get("validity_preserving", 0) + gs.get("validity_preserving_component_differs", 0),
                          gs.get("equivalent_control", 0) + gs.get("perturbation_equivalent", 0), gs.get("unresolved", 0) + gs.get("flipping_if_original_true", 0) + gs.get("meaning_differs_validity_unknown", 0), gs.get("failed", 0)]
                out_rows.append(r)
        return out_rows
    tax_head = ["Instance", "What changes", "Example (<del>removed</del> <ins>added</ins>)", "Chosen by"]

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
    CM = json.loads((R / "extras" / "category_matched.json").read_text()) if (R / "extras" / "category_matched.json").exists() else {}
    cmg = CM.get("goedel", {})
    cat_rows = [[f"{t} · {E(REGISTRY[t].name)}", g[f"A_{t}|final"]["n_test_unfaithful"], f3(g[f"A_{t}|final"]["auroc"]), f3(pc.get(t)), f3((g.get(f"C1_{t}|final") or g.get(f"U_{t}|final") or {}).get("auroc")),
                 f3(cmg.get("A_lean_last", {}).get(f"M_{t}", {}).get("auroc")), f3(cmg.get("A_nl_last", {}).get(f"A_{t}", {}).get("auroc")) + " → " + f3(cmg.get("A_nl_last", {}).get(f"M_{t}", {}).get("auroc"))]
                for t in ("T1", "T2", "T3", "T4", "T5", "T6") if f"A_{t}|final" in g]
    model_rows = [[MODELS[m], f3(s_["B1|final"]["auroc"]), f3(s_.get("V1|final", {}).get("auroc")), f3(s_.get("V6|final", {}).get("auroc"))] for m, s_ in sel.items()]
    X = R / "extras"; J = R / "judges"
    rd = lambda p: json.loads(p.read_text()) if p.exists() else {}
    rg = lambda xs, nd=2: (f"{min(xs):.{nd}f}–{max(xs):.{nd}f}" if min(xs) != max(xs) else f"{min(xs):.{nd}f}") if xs else "–"
    is_pilot = cfg["project"]["run"].startswith("pilot")
    PILOT = R.parent / "pilot_v1"
    SWJ = rd(R / "sweep" / "sweep.json").get("selected", {})
    sel_name = ((f"top {SWJ['rep'].split('k=')[1]} attention heads" if SWJ.get("rep", "").startswith("heads") else SWJ.get("rep", "")) + (", MLP" if SWJ.get("clf", "").startswith("mlp") else ", linear")) if SWJ else "selected probe"
    pvj, jev, cb, sdj, rpt = rd(J / "probe_vs_judge.json"), rd(J / "eval.json"), rd(X / "control_b.json"), rd(X / "seeds.json"), rd(X / "reporting.json")
    import shutil
    (out / "figures").mkdir(exist_ok=True)
    for f_ in (X / "figures").glob("*.png") if (X / "figures").exists() else []:
        shutil.copy(f_, out / "figures" / f_.name)
    JN = {"qwen7b:direct": "Qwen2.5-7B", "llama8b:direct": "Llama-3.1-8B", "qwen7b:cot": "Qwen2.5-7B, reasoning", "llama8b:cot": "Llama-3.1-8B, reasoning",
          "qwen7b:direct_vllm": "Qwen2.5-7B, one word (vLLM rerun)", "llama8b:direct_vllm": "Llama-3.1-8B, one word (vLLM rerun)"}
    TN = {"B1": "Truth-flipping vs originals", "V1": "Still true vs originals", "V6": "Still true vs equivalent rewrites", "V4": "Both kinds vs originals"}
    dci = lambda v: f"{v['diff']:+.3f} <span class='muted'>[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]</span>"
    jrows = []
    for m in [m for m in pvj if m in MODELS]:
        for t in ("B1", "V1", "V6"):
            x = pvj[m].get(t, {}); q, l = x.get("qwen7b:direct"), x.get("llama8b:direct")
            if q and l:
                jrows.append([MODELS[m] if t == "B1" else "", TN[t], f3(q["probe"]), f3(q["judge"]), f3(l["judge"]), dci(q), dci(l)])
    cot_done = [k for k in jev if k.endswith(":cot")]
    cbg = cb.get("models", {}).get("goedel", {})
    sd_sel = sdj.get("families", {}).get("linear / heads", {})
    robust = ""
    if cbg and sd_sel:
        robust = f"""
  <h3>Controls on the selected probe</h3>
  <dl>
    <dt>Same problem, same length</dt><dd>Each unfaithful edit scored against its own original (same problem; median length difference 0 tokens): the edit gets the higher score in {100 * cbg['B1']['own_original']['share_ranked_above_own_original']:.1f}% of truth-flipping pairs and {100 * cbg['V1']['own_original']['share_ranked_above_own_original']:.1f}% of still-true pairs (Goedel; other models {', '.join(f"{100 * cb['models'][m]['V1']['own_original']['share_ranked_above_own_original']:.0f}%" for m in ('kimina', 'herald', 'stepfun') if m in cb['models'])} on still-true).</dd>
    <dt>Matched surface form</dt><dd>Faithful and unfaithful test rows matched on token count, number of numerals and number of operators (coarsened exact matching; after matching no surface feature separates the classes, AUROC 0.47–0.55). Goedel AUROC after matching: {cbg['B1']['matched']['auroc_weighted']:.3f} / {cbg['V1']['matched']['auroc_weighted']:.3f} / {cbg['V6']['matched']['auroc_weighted']:.3f} for the three comparisons, against {cbg['B1']['matched']['auroc_unmatched']:.3f} / {cbg['V1']['matched']['auroc_unmatched']:.3f} / {cbg['V6']['matched']['auroc_unmatched']:.3f} before.</dd>
    <dt>Seeds</dt><dd>Seeds 42, 123 and 456 (they change the rows used to rank heads, the classifier's initialisation and the balancing of negatives): the selected configuration wins validation under all three; its mean validation AUROC is {sd_sel['val_mean']:.3f} ± {sd_sel['val_sd']:.4f}, mean test {sd_sel['test_mean']:.3f} ± {sd_sel['test_sd']:.4f}.</dd>
  </dl>"""
    POS = rd(R / "positions" / "positions.json")
    PORDER = [("A_nl_last", "Informal first", "last informal token", "nothing of the Lean"), ("A_lean_last", "Informal first", "last Lean token", "informal, then Lean"),
              ("A_lean_mean", "Informal first", "mean over Lean tokens", "informal, then Lean"), ("A_final", "Informal first", "final input token", "everything"),
              ("B_lean_last", "Lean first", "last Lean token", "the Lean only"), ("B_nl_mean", "Lean first", "mean over informal tokens", "Lean, then informal"),
              ("B_nl_last", "Lean first", "last informal token", "Lean, then informal"), ("B_final", "Lean first", "final input token", "everything")]
    def _pos_rows(full=False):
        rows = []
        for k, order, where, seen in PORDER:
            v = POS.get("positions", {}).get(k)
            if not v:
                continue
            gm = v["models"].get("goedel", {})
            mean = lambda t: float(np.mean([v["models"][m][t]["auroc"] for m in v["models"] if t in v["models"][m]]))
            r = [order, E(where), E(seen), E(v["rep"].replace("heads|k=", "top ").replace("resid|d=", "residual at depth ")) + (" heads" if v["rep"].startswith("heads") else "") + "; " + ("linear" if v["clf"].startswith("linear") else "MLP"), f3(v["mean_val_auroc"])]
            r += [f3(gm.get(t, {}).get("auroc")) for t in ("B1", "V1", "V6")] + [" / ".join(f3(mean(t)) for t in ("B1", "V1", "V6"))]
            if full:
                r += [" / ".join(f3(gm.get(t, {}).get("auroc")) for t in ("A_T1", "A_T2", "A_T3", "A_T4"))]
            rows.append(r)
        return rows
    def pos_text():
        P_ = POS["positions"]; T3 = ("B1", "V1", "V6")
        nl = [P_["A_nl_last"]["models"][m][t]["auroc"] for m in P_["A_nl_last"]["models"] for t in T3]
        best = max(P_, key=lambda k: P_[k]["mean_val_auroc"])
        bl = [P_["B_lean_last"]["models"]["goedel"][t]["auroc"] for t in T3]
        al = [P_["A_lean_last"]["models"]["goedel"][t]["auroc"] for t in T3]
        dd = [x["diff"] for m, r_ in POS.get("minus_lean_first", {}).items() for t, v in r_.items() if t in T3 for k, x in v.items() if k in ("B_nl_last", "B_final")]
        sig = sum(1 for m, r_ in POS.get("minus_lean_first", {}).items() for t, v in r_.items() if t in T3 for k, x in v.items() if k in ("B_nl_last", "B_final") and (x["ci"][0] > 0 or x["ci"][1] < 0))
        B1S = rd(R.parent / f"{cfg['project']['run']}_bs1" / "extras" / "category_matched.json").get("stepfun", {}).get("A_nl_last", {})
        art = ""
        if max(nl) > 0.56:
            art = (f" The last informal token, read before the Lean, should be at chance; here it reads {rg(nl)}. This is a numerical artefact, not information: identical inputs get slightly different activations depending on how their batch was padded, and the probe picks that up."
                   + (f" Recomputed without padding (StepFun), the problem-matched check falls to {rg([v['auroc'] for k, v in B1S.items() if k.startswith('M_')])}, and every result at the Lean positions changes by at most 0.003." if B1S else ""))
        else:
            art = f" The last informal token, read before the Lean, is at chance ({rg(nl)}), as it must be."
        return (f"<p>{art} The strongest position is {'the last Lean token when the informal statement comes first' if best == 'A_lean_last' else best} (validation {P_[best]['mean_val_auroc']:.3f}; final token {P_['A_final']['mean_val_auroc']:.3f}). "
                f"With the Lean first, the last Lean token has seen only the Lean: {' / '.join(f3(x) for x in bl)} on Goedel, against {' / '.join(f3(x) for x in al)} at the last Lean token when the text comes first. "
                f"Reading the informal statement after the Lean changes the score by {dd and (f'{min(dd):+.2f} to {max(dd):+.2f}'.replace('-', '−'))} ({sig} of {len(dd)} differences significant). So the comparison with the text is mostly computed when the model reads the Lean after the text, the order autoformalizers are trained on.</p>")
    pos_head = ["Token order", "Read at", "Has seen", "Selected configuration", "Validation AUROC", "Goedel: truth-flipping", "still true", "vs rewrites", "Mean of 4 models (3 comparisons)"]
    import numpy as np
    pos_block = ("<h3>Where the signal is read</h3><p>Because the models read left to right, a position can only use what came before it. The pair was also presented in the reverse order (Lean first, then the informal statement), and probes were swept separately at each position: residual stream at five depths, three depths together, top 16 or 64 attention heads, linear and MLP classifiers, one configuration per position chosen on validation across the four models.</p>"
                 + table(pos_head, _pos_rows(), num=(4, 5, 6, 7)) +
                 pos_text()) if POS else ""
    def judge_sentence(D, who):
        """D: model -> comparison -> {diff, ci}.  One sentence on how the probes compare with a judge."""
        parts, ties = [], []
        for t, lab in (("B1", "truth-flipping"), ("V1", "still-true"), ("V6", "against rewrites")):
            ds = [D[m][t]["diff"] for m in D if t in D[m]]
            if ds:
                parts.append(f"{min(ds):+.2f} to {max(ds):+.2f} {lab}")
            ties += [f"{MODELS.get(m, m).split('-')[0].split('_')[0]} ({lab})" for m in D if t in D[m] and D[m][t]["ci"][0] <= 0]
        return (f"Against {who} the probes lead by {'; '.join(parts)}" + (f"; ties (interval includes zero): {', '.join(ties)}." if ties else "; every lead is significant."))
    PC = rd(R / "extras_A_lean_last" / "summary.json")
    pc_line = ""
    if PC.get("control_b", {}).get("goedel"):
        cg = PC["control_b"]["goedel"]; sds = [np.std([v["test"] for v in x.values()]) for m in PC["seeds"] for t, x in PC["seeds"][m].items() if t in ("B1", "V1", "V6")]
        pvjq = PC.get("probe_vs_judge", {})
        pc_line = ("<p><strong>Controls at the last Lean token.</strong> Re-run with the selected configuration at this position: each edit outranks its own original in "
                   + f"{100 * cg['B1']['own_original']:.0f}% of truth-flipping and {100 * cg['V1']['own_original']:.0f}% of still-true pairs (Goedel); after matching surface form the AUROC is {cg['B1']['matched']:.3f} / {cg['V1']['matched']:.3f} / {cg['V6']['matched']:.3f}; "
                   + f"seed spread at most ±{max(sds):.3f}. " + judge_sentence({m: {t: {"diff": float(v.split(': ')[1].split(' ')[0]), "ci": [float(x) for x in v.split('[')[1].rstrip(']').split(', ')]} for t, x in r_.items() for j_, v in x.items() if j_ == "qwen7b:direct"} for m, r_ in pvjq.items() if m in MODELS}, "the Qwen judge") + "</p>")
    PVJ = rd(PILOT / "judges" / "probe_vs_judge.json"); LOC = rd(PILOT / "sweep" / "lean_only_control.json"); PCg = rd(PILOT / "extras_A_lean_last" / "summary.json"); jevg = rd(PILOT / "judges" / "eval.json")
    enc = list(MODELS) + [m for m in GENERAL if m in PVJ]
    gen_rows = []
    for m in enc:
        if m not in PVJ:
            continue
        fin = [PVJ[m].get(t, {}).get(next(iter(PVJ[m].get(t, {"x": 0}))), {}).get("probe") if PVJ[m].get(t) else None for t in ("B1", "V1", "V6")]
        ll = [PCg.get("auroc", {}).get(m, {}).get(t, {}).get("auroc") for t in ("B1", "V1", "V6")]
        lo_ = [LOC.get(m, {}).get(t, {}).get("lean_only_own_heads", {}).get("auroc") for t in ("B1", "V1", "V6")]
        gen_rows.append([E(MODELS.get(m) or GENERAL.get(m)), "autoformalizer" if m in MODELS else "general chat model", " / ".join(f3(x) for x in fin), " / ".join(f3(x) for x in ll), " / ".join(f3(x) for x in lo_)])
    gen_block = ""
    if any(m in PVJ for m in GENERAL):
        jq = jevg.get("qwen7b:direct", {}); jl = jevg.get("llama8b:direct", {})
        own = lambda m, t: PCg.get("auroc", {}).get(m, {}).get(t, {}).get("auroc")
        gen_block = ("<h3>Is a specialist autoformalizer needed? <span class='muted' style='font-weight:400'>(pilot data)</span></h3>" + table(["Encoder", "Kind", "Final token: truth-flipping / still true / vs rewrites", "Last Lean token", "Lean statement alone"], gen_rows) +
                     "<p class='muted'>Pilot run (445 problems), not yet repeated at scale. Top 64 heads, linear, for every encoder; Lean alone uses heads re-ranked on the Lean-only pass. The two general models are the same ones used as judges.</p>"
                     + (f"<p>The same model read two ways: Qwen2.5-7B's answer to the faithfulness question scores {f3(jq.get('B1', {}).get('auroc'))} / {f3(jq.get('V1', {}).get('auroc'))} / {f3(jq.get('V6', {}).get('auroc'))}; a probe on its internal states at the last Lean token scores {f3(own('qwen7b_general', 'B1'))} / {f3(own('qwen7b_general', 'V1'))} / {f3(own('qwen7b_general', 'V6'))}. For Llama-3.1-8B: answer {f3(jl.get('B1', {}).get('auroc'))} / {f3(jl.get('V1', {}).get('auroc'))} / {f3(jl.get('V6', {}).get('auroc'))}, probe {f3(own('llama8b_general', 'B1'))} / {f3(own('llama8b_general', 'V1'))} / {f3(own('llama8b_general', 'V6'))}.</p>"
                        "<p>So a specialist is not needed: a general chat model's states, read at the last Lean token, are about as informative as an autoformalizer's, and reading them beats asking the same model. One difference: the general models' states read the Lean statement alone better (0.93–0.94 on truth-flipping edits), so for them the informal statement adds only about 0.03 on truth-flipping edits, 0.01–0.07 on still-true edits and 0.10–0.12 against rewrites; for the autoformalizers it adds 0.07–0.12, 0.08–0.12 and 0.04–0.07.</p>" if jq and own('qwen7b_general', 'B1') else ""))
    logs_link = f"<a href='{a.logs_url}'>FormalIn2-Logs</a>" if a.logs_url else "FormalIn2-Logs"
    clean = f"""<title>FormalIn2</title>{CSS}
<div class="wrap">
<header>
  <div class="eyebrow">FormalIn2 · Lean-side perturbations · {'pilot' if is_pilot else 'scale run'} · {stamp}</div>
  <h1>FormalIn2</h1>
  <p>A second route to the question FormalIn asks. Settings and results that would go in the main text; the full record, including what went wrong, is in {logs_link}.</p>
  <div class="note"><strong>Scope.</strong> {st['originals_faithful']} source problems from two competition datasets (miniF2F and Lean-Workbook); a taxonomy mostly chosen by Claude, with two categories from a Lean expert's examples. The probe beats a probe that reads the Lean statement alone by {rg([lo_all[m][t]['pair']['auroc'] - lo_all[m][t]['lean_only_own_heads']['auroc'] for m in lo_all if m in MODELS for t in ('B1', 'V1', 'V6') if lo_all[m][t].get('pair')])} AUROC and beats size-matched judges, but the Lean statement alone still carries much of the signal ({rg([lo_all[m][t]['lean_only_own_heads']['auroc'] for m in lo_all if m in MODELS for t in ('B1', 'V1', 'V6')])}). Real collections are the next test.</div>
</header>

<section>
  <h2>1. Goal</h2>
  <p><strong>A lightweight faithfulness checker for natural-language–Lean pairs.</strong> It reads a pair with one forward pass of a 7–8B model and a linear probe on a few attention heads, and says whether the Lean statement says what the text says. It is extensible to any kind of error that can be reproduced by perturbing a correct Lean statement: adding a category means writing a generator and letting Lean certify the edits. And it runs over whole collections, flagging the pairs likely to be unfaithful, by category, so that people or an agent check a short list instead of everything.</p>
  <p>The research question behind it is the one FormalIn asks: <strong>can the internal states of a language model identify an unfaithful autoformalization?</strong> An autoformalization is unfaithful when the Lean statement does not say what the informal statement says, whether or not it can be proved. FormalIn approached this from the model's own outputs on corrupted inputs; here we start from pairs known to correspond, break the Lean side in controlled, named ways, and ask whether a classifier on the model's internal states can tell.</p>
</section>

<section>
  <h2>2. Method</h2>
  <ol>
    <li><strong>Corresponding pairs.</strong> Take informal statements with a Lean formalization that is known to match. Any autoformalization dataset serves; we use miniF2F and Lean-Workbook.</li>
    <li><strong>A taxonomy of unfaithful formalization.</strong> Name the kinds of mismatch the probes should learn to recognise (section 3.1).</li>
    <li><strong>Controlled perturbation.</strong> Apply each kind to the syntax tree of the correct Lean statement, producing a synthetic unfaithful formalization of that kind. Lean then certifies that the result compiles and that its meaning really changed; edits that cannot be certified are set aside. <span class="muted">The edits are made on a lossless token tree of the statement, not yet on Lean's own syntax tree.</span></li>
    <li><strong>Encoding.</strong> A language model reads the informal statement together with the perturbed Lean statement. We use four specialist autoformalizers (Goedel first); on the pilot, a general chat model of the same size works about as well (section 3.4).</li>
    <li><strong>Probing.</strong> Read the internal states the model produced and fit a classifier on the training problems to predict that kind of unfaithfulness. Then merge two, several or all kinds, to see what is gained or lost as the classifier is asked for a more general notion of unfaithfulness.</li>
    <li><strong>Testing.</strong> Score held-out problems. Then score state-of-the-art autoformalizers in the wild, which today are agentic systems such as Claude Code or Codex, not specialist models: ask them to formalize hard statements, and when our classifier flags the result, check by hand how often it is right. <span class="muted">The second half has not been run.</span></li>
  </ol>
</section>

<section>
  <h2>3. Experiments</h2>
  <h3>3.1 Taxonomy</h3>
  <p><strong>Sources.</strong> The seven categories and their example transformations come from the project plan, which was drafted with Claude. The instances under T1–T4 were chosen by Claude while implementing it. T5 and T6 follow two examples given by a Lean expert (natural numbers become reals; if A and B then C becomes if A then C); the other variants under them were added by Claude. T7 is on hold.{' The pilot data predates T5 and T6, so they have no examples here; they are part of the scale run.' if 'T5' not in st['groups_by_taxonomy'] else ''}</p>
  {table(tax_head, tax_rows(False))}
  <p class="muted">Each example is a real perturbation from the data, shown without its proof. T1–T3 edit only the conclusion; T4 edits only hypotheses; T5 changes types; T6 drops a clause. "EQ" rewrites change the text and keep the meaning; they are controls, not unfaithful examples.</p>

  <h3>3.2 Setting</h3>
  <dl>
    <dt>Encoding model</dt><dd>Goedel-Formalizer-V2-8B (primary). Kimina-Autoformalizer-7B, Herald_translator and StepFun-Formalizer-7B run through the same pipeline.</dd>
    <dt>Data</dt><dd>{st['source_examples']} problems: {', '.join(f'{v} from {k}' for k, v in st['originals_by_dataset'].items())}. {st['originals_faithful']} compile under Lean 4.33 with current Mathlib and are used.</dd>
    <dt>Perturbations</dt><dd>{st['candidates']} candidates from {', '.join(t for t in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6') if t in st['groups_by_taxonomy'])} and the equivalent rewrites; up to one per instance and four per category for each problem. The main comparisons use T1–T4 so that they stay comparable across runs; T5 and T6 have their own experiments.</dd>
    <dt>Unfaithful, kind 1</dt><dd><strong>Truth-flipping</strong>: {n_flip} edits with a Lean proof of the original and a Lean proof that the edited statement is false.</dd>
    <dt>Unfaithful, kind 2</dt><dd><strong>Still true, meaning changed</strong>: {n_vp} edits where both statements are proved and neither follows from the other by simple steps; {n_vpc} also have a Lean witness that the edited part differs.</dd>
    <dt>Faithful</dt><dd>The {st['originals_faithful']} original pairs, and {n_ctl} equivalent rewrites proved equivalent in Lean.</dd>
    <dt>Split</dt><dd>70 / 15 / 15 by source problem, stratified by dataset and topic; every variant of a problem stays in its split.{(' The two sources overlap a little: ' + str(rpt['overlap']['summary']['natural_language']['near_duplicates_cos>=0.9']) + ' of the ' + str(rpt['overlap']['summary']['natural_language']['n_minif2f']) + ' miniF2F problems appear almost verbatim in Lean-Workbook, so results across the two datasets are not fully independent.') if rpt.get('overlap') else ''}</dd>
    <dt>Model input</dt><dd>"Natural language statement: … Lean formalisation: …" as one user turn in the model's chat format. No label or category appears in the input.</dd>
    <dt>Internal state</dt><dd>Residual stream at the final input token, every layer.</dd>
    <dt>Classifier</dt><dd>Logistic regression on standardised activations, one per layer; layer and regularisation chosen on the validation problems.</dd>
    <dt>Baselines</dt><dd>Judges of the autoformalizers' size, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, asked whether the Lean statement is a faithful formalization of the informal one (score: log-probability of TRUE minus FALSE as the one-word answer; same prompt as in FormalIn). The same probe on the Lean statement alone; TF-IDF of the Lean text; ModernBERT fine-tuned on the informal and Lean text. All on the same rows and split.</dd>
  </dl>

  {params_section(R, sel, cfg)}
  {sweep_block(R)[0]}
  <h3>3.4 Results (test AUROC, Goedel)</h3>
  {chart(g)}
  <p class="muted">Dots are test AUROC; bars are 95% intervals from resampling test problems. Hover a dot for the numbers.</p>
  {table(["Comparison", "Test unfaithful / faithful", "Selected probe: attention heads, pair", "Same, Lean alone", "Linear one-layer probe, pair", "Same, Lean alone", "TF-IDF", "ModernBERT"], res_rows, num=(1,))}
  <p class="muted">The chart shows the linear one-layer probe. The selected probe ({sel_name}, shared by the four models) is in the first two columns; its Lean-alone control re-ranks the heads on activations from the Lean statement alone, so it gets the same chance to pick its best heads.</p>
  {table(["Encoding model", "Truth-flipping: pair / Lean alone", "Still true: pair / Lean alone", "Still true vs rewrites: pair / Lean alone"], [[MODELS[m]] + [f"{f3(lo_all[m][t]['pair']['auroc'])} / {f3(lo_all[m][t]['lean_only_own_heads']['auroc'])}" for t in ("B1", "V1", "V6")] for m in lo_all if m in MODELS], num=(1, 2, 3)) if lo_all else ""}
  <p>With the selected probe, seeing the informal statement adds, over the Lean statement alone, {'; '.join(f"{rg([lo_all[m][t]['pair']['auroc'] - lo_all[m][t]['lean_only_own_heads']['auroc'] for m in lo_all if m in MODELS and lo_all[m][t].get('pair')])} {lab}" for t, lab in (('B1', 'on truth-flipping edits'), ('V1', 'on still-true edits'), ('V6', 'against equivalent rewrites')))} AUROC (four autoformalizers).</p>
  <p>The probe separates both kinds of unfaithful statement from faithful ones, and beats the text baselines in each comparison. The second and third rows contain only true statements, so truth value cannot explain them; the third compares two groups that were both edited. In every row the probe that sees only the Lean statement is not far behind, which is the caveat stated at the top.</p>
  {('<h3>Against size-matched judges</h3>' + table(["Encoding model", "Comparison", "Selected probe", "Qwen2.5-7B judge", "Llama-3.1-8B judge", "Probe − Qwen", "Probe − Llama"], jrows, num=(2, 3, 4)) + '<p class="muted">Same test rows for every scorer; differences with 95% intervals from resampling test problems. Judge scores are the one-word answer; the variant that reasons before answering is ' + ('weaker (' + ', '.join(f"{JN[k].split(',')[0]} {' / '.join(f3(jev[k][t]['auroc']) for t in ('B1', 'V1', 'V6') if t in jev[k])}" for k in jev if k.endswith(':cot')) + '), so the one-word score is the stronger baseline; details on FormalIn2-Logs.' if cot_done else 'still running.') + '</p><p>' + judge_sentence({m: {t: pvj[m][t]['qwen7b:direct'] for t in ('B1', 'V1', 'V6') if 'qwen7b:direct' in pvj[m].get(t, {})} for m in pvj if m in MODELS}, 'the Qwen judge') + ' ' + judge_sentence({m: {t: pvj[m][t]['llama8b:direct'] for t in ('B1', 'V1', 'V6') if 'llama8b:direct' in pvj[m].get(t, {})} for m in pvj if m in MODELS}, 'the Llama judge') + ' The judges are weakest where the edit keeps the statement true and the comparison is with another rewritten statement.</p>') if jrows else ''}
  {robust}
  {pos_block}
  {pc_line}
  {gen_block}
  <h3>One probe per category, or one for all?</h3>
  {table(["Category", "Test unfaithful", "Probe trained on this category", "Joint probe, scored on this category", "Probe that never saw this category", "Selected probe, problem-matched originals", "Leak check before the Lean: all → matched originals"], cat_rows, num=(1, 2, 3, 4, 5))}
  <p class="muted">Truth-flipping edits, Goedel. The first three columns use the linear one-layer probe; for T5 and T6 "never saw this category" means trained on T1–T4 only. Merging the categories costs little. A probe that never saw a category still detects it well except for {', '.join(t for t in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6') if ((g.get(f'C1_{t}|final') or g.get(f'U_{t}|final') or {}).get('auroc') or 1) < 0.85) or 'none'}, so those kinds need their own training examples. The last two columns fix a leak: a category probe could partly recognise from the informal text which problems have edits of that kind. Restricting the faithful side to the originals of the same problems, with one edit per problem, removes it (selected probe at the last Lean token). Remaining values above 0.5 in the last column are the padding artefact described under "Where the signal is read".</p>
  {"<img src='figures/taxonomy_comparison.png' alt='Test AUROC by category for the four models: specialised probe, joint probe, and a probe that never saw the category' style='width:100%;border:1px solid var(--line);border-radius:6px;background:#fff'>" if (out / 'figures' / 'taxonomy_comparison.png').exists() else ''}
  <p class="muted">All four encoding models. Blue: a probe trained on that category only; green: the joint probe scored on that category; orange: a probe trained on the other categories (linear one-layer probe). The figure covers T1–T4; T5 and T6 are in the table above.</p>
  {(lambda bl: ('<h3>By scope of the edit</h3><p>Results barely depend on how much of the statement the edit touches. Goedel, probe trained on both kinds, against the test originals: ' + '; '.join(f"{lv} ({ {'P1': 'one component', 'P2': 'a relationship', 'P3': 'structure'}.get(lv, lv)}) {f3(v['auroc'])}, n = {v['n']}" for lv, v in bl.items()) + '.</p>') if bl else '')(rpt.get('by_level', {}).get('goedel', {}).get('V4', {}))}
  {('<h3>Errors at a fixed threshold</h3>' + "<img src='figures/confusion_goedel.png' alt='Test confusion matrices for eight experiments, Goedel' style='width:100%;border:1px solid var(--line);border-radius:6px;background:#fff'>" + (lambda c: f"<p class='muted'>Goedel, selected probe, threshold chosen on validation. The joint truth-flipping probe (B1) catches {100 * c['B1']['recall_unfaithful']:.0f}% of unfaithful edits while flagging {100 * c['B1']['false_alarm']:.0f}% of originals; the probe for still-true edits (V1) catches {100 * c['V1']['recall_unfaithful']:.0f}% of them and flags {100 * c['V1']['false_alarm']:.0f}% of originals; the probe against equivalent rewrites (V6) catches {100 * c['V6']['recall_unfaithful']:.0f}% and flags {100 * c['V6']['false_alarm']:.0f}% of the rewrites.</p>")(rpt['confusion']['goedel'])) if (out / 'figures' / 'confusion_goedel.png').exists() and rpt.get('confusion', {}).get('goedel') else ''}
  {table(["Encoding model", "Truth-flipping", "Still true, meaning changed", "Still true vs equivalent rewrites"], model_rows, num=(1, 2, 3))}
</section>

<section>
  <h2>4. Next steps</h2>
  <ul>
    <li><strong>A · Experiments still running.</strong> {' '.join(E(x) + '.' for x in running) if running else 'None at the time of writing.'} More proofs enlarge both unfaithful kinds, most of all the still-true one, which is the small one.</li>
    <li><strong>Pilot flagging study.</strong> Run the checker on real collections and have its flags checked by Claude (an agent with Lean access, blind to the score) and, on a subset, by a Lean expert. Collections with known defects come first: five benchmarks audited by "Faults in Our Formal Benchmarking" (398 machine-certified defects), Formal Conjectures, PutnamBench. Measures: precision of the flags at fixed budgets, recall of the known defects, agreement between Claude and the expert, comparison with size-matched judges.</li>
    <li><strong>Longitudinal study.</strong> The prevalence of each kind of unfaithfulness in collections of mathematics with Lean code, by year and by source: benchmarks from miniF2F (2021) to Formal Conjectures (2025–26) and their corrected releases, research-level sets (blueprint projects, AnnalsChallenge, Paper2Lean), and arXiv papers with Lean repositories. Flag counts are turned into prevalence with the pilot study's precision and recall. Plan: <code>new_plan/docs/PURPOSE_AND_STUDIES.md</code>.</li>
    <li><strong>B · Check the taxonomy against Lean experts.</strong> Under way: a Lean expert supplied the examples behind T5 (natural numbers become reals) and T6 (if A and B then C becomes if A then C), which are now implemented; T7 is on hold because its meaning was unclear to the expert. T1–T4 were chosen by Claude and still need review.</li>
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
    <li>Plan milestones M0–M6 have all been run, on the pilot (500 problems) and on a scale run (2,988 problems). T1–T6 are implemented; T7 is registered and returns <code>not_implemented</code> (on hold).</li>
    <li>{'Pilot' if is_pilot else 'This run'}: {st['source_examples']} source problems, {st['originals_faithful']} usable, {st['originals_proved']} with a Lean proof of the original; {st['candidates']} candidate perturbations; {n_flip} truth-flipping and {n_vp} still-true unfaithful examples; {n_ctl} equivalent controls.</li>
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
  <h2>Size-matched judges</h2>
  {table(["Judge", "Experiment", "Test unfaithful / all", "AUROC"], [[E(JN.get(j, j)), E(t), f"{x['n_test_unfaithful']} / {x['n_test']}", ci(x)] for j, v in jev.items() for t, x in v.items()], num=(2,)) if jev else '<p>Not run yet.</p>'}
  {table(["Encoding model", "Comparison", "Probe", "Judge", "Judge score", "Probe − judge [95% CI]"], [[E(MODELS.get(m) or GENERAL.get(m, m)), TN.get(t, t), f3(v['probe']), E(JN.get(j, j)), f3(v['judge']), dci(v)] for m, r in pvj.items() for t, x in r.items() for j, v in x.items()], num=(2, 4)) if pvj else ''}
  <p class="muted">Prompt: the FormalIn faithfulness prompt ("Is the Lean 4 statement a faithful formalization of the informal statement (same hypotheses, same conclusion, nothing weakened, strengthened or left out)?"). One-word score: log P(TRUE) − log P(FALSE), summing the probability of every vocabulary token that begins either word. Run with Hugging Face transformers on CPU (no GPU was free), bfloat16, on all 680 test rows. The reasoning variant (five sampled answers, share of TRUE) {'is included above.' if cot_done else 'is still running on CPU.'}</p>
</section>

<section>
  <h2>Read positions and token order</h2>
  {table(pos_head + ["Goedel, category probes T1 / T2 / T3 / T4"], _pos_rows(full=True), num=(4, 5, 6, 7)) if POS else '<p>Not run yet.</p>'}
  {table(["Encoding model", "Comparison", "Last informal token minus last Lean token (Lean first)", "Final token minus last Lean token (Lean first)"], [[MODELS[m], TN.get(t, t), dci(v["B_nl_last"]), dci(v["B_final"])] for m, r in POS.get("minus_lean_first", {}).items() for t, v in r.items() if t in ("B1", "V1", "V6") and "B_nl_last" in v and "B_final" in v]) if POS else ''}
  <p class="muted">Same forward pass, so the difference is what the informal statement adds once the Lean has been read. Each position uses its own selected configuration; 95% intervals from resampling test problems.</p>
  <p><strong>Two leaks found, both fixed.</strong> (1) Problem selection: edits of a category exist only for some problems (hypothesis edits need hypotheses), so a category probe could recognise such problems from the informal text. Fixed by problem-matched tasks: the faithful side is the originals of the same problems, with one edit per problem. (2) Padding: identical inputs get slightly different activations depending on how their batch was padded (bfloat16), and batches are formed by length, which differs between originals and edits. At positions that cannot see the edit this gives up to about 0.75 AUROC. Control: StepFun recomputed one row at a time without padding (run <code>scale_v2_bs1</code>): the matched leak check falls to 0.47–0.51 and every result at the Lean positions changes by at most 0.003.</p>
</section>

<section>
  <h2>Control B: surface form</h2>
  {table(["Comparison", "Feature", "Faithful mean", "Unfaithful mean", "AUROC of the feature alone"], [[TN[t], E(n), f"{x['faithful']:.1f}", f"{x['unfaithful']:.1f}", f3(x['auroc_alone'])] for t, v in cb.get('surface_means', {}).items() for n, x in v.items()], num=(2, 3, 4)) if cb else ''}
  <p class="muted">Test rows. Still-true edits are longer than originals on average (they include inserted hypotheses), so length alone reaches {max([x['auroc_alone'] for x in cb.get('surface_means', {}).get('V1', {}).values()] or [0]):.2f} there; for truth-flipping edits no feature exceeds {max([x['auroc_alone'] for x in cb.get('surface_means', {}).get('B1', {}).values()] or [0]):.2f}.</p>
  {table(["Encoding model", "Comparison", "Edit ranked above its own original", "Rows kept by matching", "AUROC, matched", "AUROC, all rows", "AUROC by token-length quartile"], [[E(MODELS.get(m) or GENERAL.get(m, m)), TN[t], (f"{100 * x['own_original']['share_ranked_above_own_original']:.1f}% of {x['own_original']['pairs']}" if x.get('own_original') else '–'), f"{x['matched']['kept']} of {x['matched']['of']}", f3(x['matched']['auroc_weighted']), f3(x['matched']['auroc_unmatched']), ' · '.join(f3(q['auroc']) for q in x['by_length_quartile'].values())] for m, r in cb.get('models', {}).items() for t, x in r.items()], num=(3, 4, 5)) if cb else ''}
  <p class="muted">Selected probe (top 64 heads, linear). "Own original": each unfaithful variant against the original of the same problem, which has essentially the same length. Matching: coarsened exact matching on token count (quartiles), numerals (0, 1–2, 3+) and operators (tertiles), faithful rows weighted to the unfaithful distribution; after matching every surface feature has AUROC 0.47–0.55.</p>
</section>

<section>
  <h2>Seeds</h2>
  {table(["Family (best configuration)", "Validation AUROC, mean ± sd", "Test AUROC, mean ± sd", "Validation by seed (42 / 123 / 456)"], [[E(f), f"{v['val_mean']:.4f} ± {v['val_sd']:.4f}", f"{v['test_mean']:.4f} ± {v['test_sd']:.4f}", ' / '.join(f"{x:.4f}" for x in v['by_seed_val'].values())] for f, v in sorted(sdj.get('families', {}).items(), key=lambda kv: -kv[1]['val_mean'])], num=(1, 2)) if sdj else ''}
  <p class="muted">Means over four models and three comparisons. The seed changes the training rows used to rank heads, the MLP initialisation and the balancing of negatives; the configuration and the split are fixed. Validation winner under each seed: {', '.join(f'{k}: {E(v)}' for k, v in sdj.get('validation_winner_by_seed', {}).items())}.</p>
  {table(["Model / comparison", "Selected probe, test AUROC mean ± sd over seeds"], [[E(k), f"{v['mean']:.3f} ± {v['sd']:.3f}"] for k, v in sdj.get('selected_per_model_task', {}).items()], num=(1,)) if sdj else ''}
</section>

<section>
  <h2>Reporting items</h2>
  <h3>Confusion matrices (Goedel, selected probe)</h3>
  {"<img src='figures/confusion_goedel.png' alt='Confusion matrices for eight experiments, Goedel' style='width:100%;max-width:960px;border:1px solid var(--line);border-radius:6px;background:#fff'>" if (out / 'figures' / 'confusion_goedel.png').exists() else ''}
  {table(["Experiment", "Threshold (validation)", "Matrix [[faithful→faithful, faithful→unfaithful], [unfaithful→faithful, unfaithful→unfaithful]]", "Unfaithful caught", "Faithful flagged"], [[t, f"{v['threshold']:.2f}", E(str(v['matrix'])), f"{100 * v['recall_unfaithful']:.0f}%", f"{100 * v['false_alarm']:.0f}%"] for t, v in rpt.get('confusion', {}).get('goedel', {}).items()], num=(1, 3, 4)) if rpt else ''}
  <h3>Taxonomy comparison</h3>
  {"<img src='figures/taxonomy_comparison.png' alt='Specialised, joint and unseen-category AUROC per category and model' style='width:100%;max-width:960px;border:1px solid var(--line);border-radius:6px;background:#fff'>" if (out / 'figures' / 'taxonomy_comparison.png').exists() else ''}
  <h3>By perturbation level</h3>
  {table(["Model", "Probe", "Level", "Test edits", "AUROC vs test originals"], [[MODELS[m], t, lv, v['n'], f3(v['auroc'])] for m, r in rpt.get('by_level', {}).items() for t, x in r.items() for lv, v in x.items()], num=(3, 4)) if rpt else ''}
  <p class="muted">B1: probe trained on truth-flipping edits; V4: probe trained on both kinds. P1 = one component, P2 = a relationship, P3 = structure (scope, not severity).</p>
  <h3>By subtype (Goedel, probe trained on both kinds)</h3>
  {table(["Subtype", "Test edits", "AUROC vs test originals"], [[E(k), v['n'], f3(v['auroc'])] for k, v in rpt.get('by_subtype', {}).get('goedel', {}).get('V4', {}).items()], num=(1, 2)) if rpt else ''}
  <h3>Overlap between the two datasets</h3>
  {('<p>Each of the ' + str(rpt['overlap']['summary']['natural_language']['n_minif2f']) + ' sampled miniF2F problems against all 57,321 Lean-Workbook problems (TF-IDF cosine of character 3–5-grams). Informal statement: ' + str(rpt['overlap']['summary']['natural_language']['near_duplicates_cos>=0.9']) + ' near-duplicates (cosine ≥ 0.9). Lean statement (after the theorem name): ' + str(rpt['overlap']['summary']['lean_statement']['near_duplicates_cos>=0.9']) + ' at ≥ 0.9, ' + str(rpt['overlap']['summary']['lean_statement']['cos>=0.8']) + ' at ≥ 0.8. Lean-Workbook contains some competition problems verbatim (for example IMO 1959 P1), so the cross-dataset cells D3 and D4 are not fully independent. Whether the autoformalizers were trained on either dataset is not known from their model cards and was not checked.</p>' + table(["Field", "miniF2F", "Closest Lean-Workbook", "Cosine", "miniF2F text", "Lean-Workbook text"], [[f, E(x['minif2f']), E(x['workbook']), f"{x['cos']:.3f}", E(x['a'][:110]), E(x['b'][:110])] for f in ('natural_language', 'lean_statement') for x in rpt['overlap'][f]['examples'][:4]], num=(3,))) if rpt.get('overlap') else ''}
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
  <h2>Limits of what the results show</h2>
  <ul>
    <li>A probe on the Lean statement alone reaches most of the pair probe's AUROC in every comparison. The pair adds something, but the main signal is in the statement.</li>
    <li>Synthetic edits can leave statements that look unusual (a negated conclusion, an added hypothesis). The comparison with equivalent rewrites controls for "was edited", not for "looks unusual".</li>
    <li>The still-true class is uneven across instances; hypothesis insertion and domain narrowing (T5) are large shares.</li>
    <li>Many candidates remain without any certificate; coverage depends on proof search.</li>
    <li>Both datasets are competition mathematics; nothing yet on research-level statements or on formalizations produced in the wild.</li>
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
