import PartFull

set_option autoImplicit false

namespace PART

/-- The edge normalization performed by frozen v3's graph decoder at identity mapping. -/
def stripSelf (inp : Inp) : Inp :=
  { inp with edges := inp.edges.filter (fun e => decide (e.1 ≠ e.2)) }

def NamedLoopFree (inp : Inp) : Prop := ∀ s, (s, s) ∉ inp.edges

theorem answer_stripSelf (inp : Inp) (h : NamedLoopFree inp) :
    answer (stripSelf inp) = answer inp := by
  apply answer_order inp (stripSelf inp) (fun _ => Iff.rfl) ?_ (fun _ => Iff.rfl)
  intro e
  change e ∈ inp.edges.filter (fun e => decide (e.1 ≠ e.2)) ↔ e ∈ inp.edges
  rw [List.mem_filter]
  constructor
  · exact fun he => he.1
  · intro he
    refine ⟨he, decide_eq_true ?_⟩
    intro hdiag
    have heq : e = (e.1, e.1) := Prod.ext rfl hdiag.symm
    exact h e.1 (heq ▸ he)

theorem acyclic_named_loopfree (inp : Inp)
    (rank : Fin (nodesOf inp).length → Nat)
    (hac : Acyclic (ofList (edgesIdx inp)) rank) : NamedLoopFree inp := by
  intro s hs
  have hn : s ∈ nodesOf inp := mem_nodesOf.mpr (Or.inr ⟨(s, s), hs, Or.inl rfl⟩)
  obtain ⟨i, hi⟩ := nameIdxOf_of_mem hn
  have hname : (nodesOf inp)[i] = s := nameIdxOf_spec hi
  have he : (i, i) ∈ edgesIdx inp := (mem_edgesIdx inp i i).mpr (by simpa only [hname] using hs)
  have hlt := hac i i (decide_eq_true he)
  exact Nat.lt_irrefl _ hlt

/-- Frozen v3's self-attack normalization is neutral throughout the acyclic domain. -/
theorem answer_stripSelf_acyclic (inp : Inp)
    (rank : Fin (nodesOf inp).length → Nat)
    (hac : Acyclic (ofList (edgesIdx inp)) rank) :
    answer (stripSelf inp) = answer inp :=
  answer_stripSelf inp (acyclic_named_loopfree inp rank hac)

end PART

#print axioms PART.answer_stripSelf
#print axioms PART.acyclic_named_loopfree
#print axioms PART.answer_stripSelf_acyclic
