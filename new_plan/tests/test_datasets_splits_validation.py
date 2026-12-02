import os
from collections import Counter

import pytest

from flp import datasets as D
from flp import validation as V
from flp.lean import Decl, Env, closed_form, run_file

ROOT = "/scratch/users/iacopog/leansteer/external"
MATHLIB = "/scratch/datasets/lean-stockfish/mathlib"
have_data = pytest.mark.skipif(not os.path.exists(ROOT + "/minif2f/minif2f.jsonl"), reason="datasets not downloaded")
have_lean = pytest.mark.skipif(not os.path.exists(MATHLIB + "/lean-toolchain"), reason="no Lean/Mathlib build")


@have_data
def test_loaders_share_a_schema_and_ids_are_stable():
    m, w = D.load_minif2f(ROOT + "/minif2f", "v"), D.load_lean_workbook(ROOT + "/leanworkbook", "v")
    assert len(m) == 488 and len(w) > 50000
    for r in m[:5] + w[:5]:
        assert list(r) == D.SCHEMA
    assert len({r["example_id"] for r in m + w}) == len(m) + len(w)
    assert [r["example_id"] for r in D.sample(m, 30, 42)] == [r["example_id"] for r in D.sample(list(reversed(m)), 30, 42)]


@have_data
def test_split_is_by_problem_and_stratified():
    rows = D.sample(D.load_minif2f(ROOT + "/minif2f", "v"), 100, 42) + D.sample(D.load_lean_workbook(ROOT + "/leanworkbook", "v"), 300, 42)
    sp = D.split(rows, 42)
    assert sp == D.split(list(reversed(rows)), 42)
    c = Counter(sp.values())
    assert (c["train"], c["validation"], c["test"]) == (280, 60, 60)
    for ds in ("miniF2F", "Lean-Workbook"):
        n = Counter(sp[r["example_id"]] for r in rows if r["dataset"] == ds)
        assert abs(n["test"] / sum(n.values()) - 0.15) < 0.04


def test_port_rewrites_only_the_binder_keyword():
    s, done = D.port("theorem t (n : ℕ) : (∑ k in Finset.range n, k) = n * (n - 1) / 2 := by sorry")
    assert s == "theorem t (n : ℕ) : (∑ k ∈ Finset.range n, k) = n * (n - 1) / 2 := by sorry" and done == ["bigop_in_to_mem"]
    assert D.port("theorem t (x : ℝ) : x = x := by sorry") == ("theorem t (x : ℝ) : x = x := by sorry", [])


def test_closed_form_and_witnesses():
    s = "theorem t (a b : ℝ) (ha : 0 ≤ a) (hb : 0 < b) : a * b > 0 := by sorry"
    assert closed_form(s) == "∀ (a b : ℝ) (ha : 0 ≤ a) (hb : 0 < b), a * b > 0"
    assert V.witness_tactics(s)[0] == "intro h; have h1 := h (0) (0) (by norm_num) (by norm_num); norm_num at h1"
    assert V.witness_tactics("theorem t (f : ℕ → ℕ) : f 0 = 0 := by sorry") == []


@have_lean
def test_certificates_compile_and_wrong_ones_do_not():
    env = Env(MATHLIB, "/scratch/users/iacopog/leansteer/tmp")
    o = "theorem w : (29 * 31 + 37 - 41) % 4 = 3 := by sorry"; p = o.replace("= 3", "= 4")
    o2 = "theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by sorry"
    weak = "theorem t (a b : ℝ) (ha : 0 ≤ a) (hb : 0 < b) : a * b > 0 := by sorry"
    same = "theorem t (a b : ℝ) (hb : 0 < b) (ha : 0 < a) : 0 < a * b := by sorry"
    d = [Decl("e1", "theorem e1 (x : ℝ) : x + = 1 := by sorry", V.AUTO), Decl("e2", "theorem e2 : y = 1 := by sorry", V.AUTO)]
    d += V.certificate_truth_value("c", o, "norm_num", p, "norm_num")              # 3 decls, all accepted
    d += V.certificate_truth_value("bad", o, "norm_num", o, "norm_num")            # ¬P cannot be proved
    d += [V.tactic_decl(f"w{i}", V.neg_sig(weak, f"w{i}"), t) for i, t in enumerate(V.witness_tactics(weak))]
    k = V.component_decls("k", weak, "0 < a", "0 ≤ a"); d += k
    q = V.equivalence_decls("q", o2, same); d += q
    r = dict(zip([x.name for x in d], run_file(env, d)))
    assert r["e1"].status == "parse_failed" and r["e2"].status == "elaboration_failed"
    assert r["c_o"].accepted and r["c_n"].accepted and r["c_cert"].accepted
    assert not r["bad_n"].accepted and not r["bad_cert"].accepted
    assert any(r[f"w{i}"].accepted for i in range(len(V.witness_tactics(weak))))   # a = 0 refutes the weakened statement
    assert any(r[x.name].accepted for x in k)
    n = len(V.EQ_LADDER)
    assert any(r[f"q_f{i}"].accepted for i in range(n)) and any(r[f"q_b{i}"].accepted for i in range(n))
    assert set(r["c_cert"].axioms) <= V.STD_AXIOMS
