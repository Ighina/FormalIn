from flp import guard

S = "theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by sorry"


def test_same_statement_ignores_name_whitespace_and_comments():
    assert guard.same_statement(S, "theorem my_thm (a b : ℝ)\n  (ha : 0 < a) -- positive\n  (hb : 0 < b) :\n  a * b > 0 := by\n  positivity") is True
    assert guard.same_statement(S, "positivity") is None


def test_changed_statements_are_caught():
    for bad in ("theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b ≥ 0 := by positivity",          # weaker conclusion
                "theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : a = 1) : a * b > 0 := by positivity",  # extra hypothesis
                "theorem t (a b : ℕ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by positivity",          # other type
                "theorem t (a b : ℝ) (hb : 0 < b) (ha : 0 < a) : a * b > 0 := by positivity"):         # reordered: still not the text we sent
        ok, why = guard.check(S, bad)
        assert not ok and "statement_changed" in why


def test_forbidden_content():
    assert guard.check(S, "theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by\n  sorry")[1] == ["sorry"]
    assert "axiom" in guard.check(S, "axiom cheat : False\ntheorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by\n  exact cheat.elim")[1]
    assert "notation_or_macro" in guard.check(S, "local notation \">\" => GE.ge\ntheorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by positivity")[1]
    assert "new_definition" in guard.forbidden("def Real.foo := 1\n")
    assert "native_decide" in guard.forbidden("  native_decide")
    assert "extra_declarations" in guard.check(S, "lemma helper : True := trivial\ntheorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by positivity")[1]
    assert guard.forbidden("  -- no sorry here\n  have h := mul_pos ha hb\n  exact h") == []          # the word in a comment does not count
    assert guard.check(S, "theorem t (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by\n  exact mul_pos ha hb") == (True, [])
