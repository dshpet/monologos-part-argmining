/-!
# PART semantic core

Finite abstract argumentation frameworks over `Fin n`, the grounded extension as the least fixed point of the
characteristic function, and the PART answers (multi-label: believed testimony-givers; binary: some claimer believed).
Core Lean 4 only (no Mathlib).

Proved here:
* `grounded_fixed`, `grounded_least`, `lfp_unique`: the grounded extension exists, is a fixed point of `F`, is below
  every fixed point, and is the only set with both properties (any framework, cycles allowed).
* `grounded_conflictFree`: no grounded argument attacks another.
* `acyclic_fixed_unique`, `acyclic_complete_iff`: under acyclicity (a ranking that attackers strictly precede)
  `F` has exactly one fixed point, so the grounded extension is the only complete extension.
* `acyclic_decided`: under acyclicity every argument is in the grounded extension or attacked by it (no argument is
  left undecided), so "exactly one correct answer" holds; with `grounded_conflictFree` this makes it a stable
  extension (conflict-free, attacking every argument outside it), and the only one, as stable extensions are complete.
* `grounded_rename`, `multi_rename`, `binary_rename`: renaming arguments by a bijection renames the answer
  (names and positions cannot change gold).
* `grounded_ofList_congr`: frameworks given as edge lists with the same members have the same grounded extension
  (testimony order and repetitions cannot change gold).
* `twoCycle_*`, `threeCycle_*`: with cycles the grounded extension still exists and is unique but can leave arguments
  undecided; the even cycle has three complete extensions, so only the grounded choice makes the answer unique.
-/

namespace PART

/-- A set of arguments, as a Boolean predicate. -/
abbrev ASet (n : Nat) := Fin n → Bool

/-- A finite argumentation framework: `att b a` means `b` attacks `a`. -/
structure AF (n : Nat) where
  att : Fin n → Fin n → Bool

variable {n : Nat}

def Sub (S T : ASet n) : Prop := ∀ a, S a = true → T a = true

theorem sub_antisymm {S T : ASet n} (h1 : Sub S T) (h2 : Sub T S) : S = T := by
  funext a
  cases hs : S a <;> cases ht : T a <;> simp_all [Sub]

/-- The characteristic function: `a` is acceptable w.r.t. `S` when every attacker of `a` is attacked by `S`. -/
def F (A : AF n) (S : ASet n) : ASet n := fun a =>
  decide (∀ b : Fin n, A.att b a = true → ∃ c : Fin n, S c = true ∧ A.att c b = true)

theorem F_true {A : AF n} {S : ASet n} {a : Fin n} :
    F A S a = true ↔ ∀ b : Fin n, A.att b a = true → ∃ c : Fin n, S c = true ∧ A.att c b = true := by
  simp [F]

theorem F_mono (A : AF n) {S T : ASet n} (h : Sub S T) : Sub (F A S) (F A T) := by
  intro a ha
  rw [F_true] at *
  intro b hb
  obtain ⟨c, hc, hcb⟩ := ha b hb
  exact ⟨c, h c hc, hcb⟩

/-- Kleene iteration of `F` from the empty set. -/
def iter (A : AF n) : Nat → ASet n
  | 0 => fun _ => false
  | k + 1 => F A (iter A k)

theorem iter_succ_sub (A : AF n) : ∀ k, Sub (iter A k) (iter A (k + 1))
  | 0 => by intro a h; simp [iter] at h
  | k + 1 => F_mono A (iter_succ_sub A k)

def card (S : ASet n) : Nat := (List.finRange n).countP S

theorem card_le (S : ASet n) : card S ≤ n := by
  have := List.countP_le_length (p := S) (l := List.finRange n)
  simpa [card, List.length_finRange] using this

theorem countP_lt {α : Type} (p q : α → Bool) :
    ∀ l : List α, (∀ x ∈ l, p x = true → q x = true) → (∃ x ∈ l, q x = true ∧ p x = false) →
      l.countP p < l.countP q
  | [], _, ⟨_, hx, _⟩ => by simp at hx
  | y :: l, hpq, ⟨x, hx, hqx, hpx⟩ => by
    have hpq' : ∀ z ∈ l, p z = true → q z = true := fun z hz => hpq z (List.mem_cons_of_mem _ hz)
    have hmono := List.countP_mono_left hpq'
    simp only [List.countP_cons]
    rcases List.mem_cons.mp hx with rfl | hxl
    · simp [hqx, hpx]; omega
    · have ih := countP_lt p q l hpq' ⟨x, hxl, hqx, hpx⟩
      cases hp : p y <;> cases hq : q y <;> simp_all <;> omega

theorem card_lt {S T : ASet n} (h : Sub S T) (hne : S ≠ T) : card S < card T := by
  apply countP_lt
  · intro x _ hx; exact h x hx
  · apply Classical.byContradiction
    intro hno
    apply hne
    funext a
    cases hs : S a <;> cases ht : T a
    · rfl
    · exact absurd ⟨a, List.mem_finRange a, ht, hs⟩ hno
    · exact absurd (h a hs) (by simp [ht])
    · rfl

theorem iter_stable_from (A : AF n) {k : Nat} (hk : iter A k = iter A (k + 1)) :
    ∀ m, iter A (k + m) = iter A k
  | 0 => rfl
  | m + 1 => by
    show F A (iter A (k + m)) = iter A k
    rw [iter_stable_from A hk m]
    exact hk.symm

theorem iter_card (A : AF n) (hne : ∀ k, k ≤ n → iter A k ≠ iter A (k + 1)) :
    ∀ k, k ≤ n + 1 → k ≤ card (iter A k)
  | 0, _ => Nat.zero_le _
  | k + 1, hk => by
    have ih := iter_card A hne k (by omega)
    have := card_lt (iter_succ_sub A k) (hne k (by omega))
    omega

theorem iter_stabilises (A : AF n) : ∃ k, k ≤ n ∧ iter A k = iter A (k + 1) := by
  apply Classical.byContradiction
  intro h
  have hne : ∀ k, k ≤ n → iter A k ≠ iter A (k + 1) := fun k hk he => h ⟨k, hk, he⟩
  have := iter_card A hne (n + 1) (Nat.le_refl _)
  have := card_le (iter A (n + 1))
  omega

/-- The grounded extension. -/
def grounded (A : AF n) : ASet n := iter A n

theorem iter_n_eq (A : AF n) : iter A n = iter A (n + 1) := by
  obtain ⟨k, hk, he⟩ := iter_stabilises A
  have h1 := iter_stable_from A he (n - k)
  have h2 := iter_stable_from A he (n + 1 - k)
  rw [show k + (n - k) = n by omega] at h1
  rw [show k + (n + 1 - k) = n + 1 by omega] at h2
  rw [h1, h2]

theorem grounded_fixed (A : AF n) : F A (grounded A) = grounded A :=
  (iter_n_eq A).symm

theorem iter_sub_prefix (A : AF n) {T : ASet n} (hT : Sub (F A T) T) : ∀ k, Sub (iter A k) T
  | 0 => by intro a h; simp [iter] at h
  | k + 1 => fun a ha => hT a (F_mono A (iter_sub_prefix A hT k) a ha)

theorem grounded_least (A : AF n) {T : ASet n} (hT : F A T = T) : Sub (grounded A) T :=
  iter_sub_prefix A (by rw [hT]; exact fun _ h => h) n

/-- The least fixed point is unique: any set that is a fixed point and below all fixed points is `grounded A`. -/
theorem lfp_unique (A : AF n) {G : ASet n} (hfix : F A G = G) (hleast : ∀ T, F A T = T → Sub G T) :
    G = grounded A :=
  sub_antisymm (hleast _ (grounded_fixed A)) (grounded_least A hfix)

def ConflictFree (A : AF n) (S : ASet n) : Prop :=
  ∀ a b, S a = true → S b = true → A.att a b = false

theorem iter_conflictFree (A : AF n) : ∀ k, ConflictFree A (iter A k)
  | 0 => by intro a b ha; simp [iter] at ha
  | k + 1 => by
    intro a b ha hb
    cases hab : A.att a b
    · rfl
    · exfalso
      obtain ⟨c, hc, hca⟩ := (F_true.mp hb) a hab
      obtain ⟨d, hd, hdc⟩ := (F_true.mp ha) c hca
      have := iter_conflictFree A k d c hd hc
      simp [this] at hdc

theorem grounded_conflictFree (A : AF n) : ConflictFree A (grounded A) := iter_conflictFree A n

/-- A complete extension: conflict-free and a fixed point of `F`. -/
def Complete (A : AF n) (S : ASet n) : Prop := ConflictFree A S ∧ F A S = S

theorem grounded_complete (A : AF n) : Complete A (grounded A) :=
  ⟨grounded_conflictFree A, grounded_fixed A⟩

/-! ## Acyclic frameworks -/

/-- Acyclicity as a ranking in which every attacker comes strictly before its target (a topological order). -/
def Acyclic (A : AF n) (rank : Fin n → Nat) : Prop := ∀ a b, A.att b a = true → rank b < rank a

theorem acyclic_fixed_agree (A : AF n) (rank : Fin n → Nat) (hac : Acyclic A rank) {S T : ASet n}
    (hS : F A S = S) (hT : F A T = T) : ∀ r a, rank a < r → S a = T a
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | r + 1, a, h => by
    rw [← hS, ← hT]
    simp only [F]
    apply decide_eq_decide.mpr
    constructor
    · intro hall b hb
      obtain ⟨c, hc, hcb⟩ := hall b hb
      refine ⟨c, ?_, hcb⟩
      have := acyclic_fixed_agree A rank hac hS hT r c (by have := hac b c hcb; have := hac a b hb; omega)
      rw [← this]; exact hc
    · intro hall b hb
      obtain ⟨c, hc, hcb⟩ := hall b hb
      refine ⟨c, ?_, hcb⟩
      have := acyclic_fixed_agree A rank hac hS hT r c (by have := hac b c hcb; have := hac a b hb; omega)
      rw [this]; exact hc

/-- Under acyclicity `F` has exactly one fixed point. -/
theorem acyclic_fixed_unique (A : AF n) (rank : Fin n → Nat) (hac : Acyclic A rank) {S : ASet n}
    (hS : F A S = S) : S = grounded A := by
  funext a
  exact acyclic_fixed_agree A rank hac hS (grounded_fixed A) (rank a + 1) a (Nat.lt_succ_self _)

/-- Under acyclicity the grounded extension is the only complete extension. -/
theorem acyclic_complete_iff (A : AF n) (rank : Fin n → Nat) (hac : Acyclic A rank) (S : ASet n) :
    Complete A S ↔ S = grounded A := by
  constructor
  · intro h; exact acyclic_fixed_unique A rank hac h.2
  · intro h; rw [h]; exact grounded_complete A

theorem acyclic_decided_lt (A : AF n) (rank : Fin n → Nat) (hac : Acyclic A rank) :
    ∀ r a, rank a < r → grounded A a = true ∨ ∃ c, grounded A c = true ∧ A.att c a = true
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | r + 1, a, h => by
    cases hg : grounded A a
    · right
      have hF : F A (grounded A) a = false := by rw [grounded_fixed]; exact hg
      have hnot : ¬ ∀ b : Fin n, A.att b a = true → ∃ c, grounded A c = true ∧ A.att c b = true := by
        intro hall; rw [F_true.mpr hall] at hF; contradiction
      apply Classical.byContradiction
      intro hno
      apply hnot
      intro b hb
      rcases acyclic_decided_lt A rank hac r b (by have := hac a b hb; omega) with hb' | hb'
      · exact absurd ⟨b, hb', hb⟩ hno
      · exact hb'
    · left; rfl

/-- Under acyclicity no argument is undecided: each is in the grounded extension or attacked by it. -/
theorem acyclic_decided (A : AF n) (rank : Fin n → Nat) (hac : Acyclic A rank) (a : Fin n) :
    grounded A a = true ∨ ∃ c, grounded A c = true ∧ A.att c a = true :=
  acyclic_decided_lt A rank hac (rank a + 1) a (Nat.lt_succ_self _)

/-! ## The PART answers and their invariance -/

/-- Multi-label answer: the believed testimony-givers. -/
def multi (A : AF n) (speakers : ASet n) : ASet n := fun a => grounded A a && speakers a

/-- Binary answer: some claimer is believed. -/
def binary (A : AF n) (claimers : ASet n) : Bool := decide (∃ a, claimers a = true ∧ grounded A a = true)

/-- The framework renamed by a bijection with inverse `τ`: argument `x` of the new framework is `τ x` of the old. -/
def rename (A : AF n) (τ : Fin n → Fin n) : AF n := ⟨fun x y => A.att (τ x) (τ y)⟩

theorem F_rename (A : AF n) (σ τ : Fin n → Fin n) (hστ : ∀ a, τ (σ a) = a) (S : ASet n) :
    F (rename A τ) (fun x => S (τ x)) = fun x => F A S (τ x) := by
  funext x
  simp only [F, rename]
  apply decide_eq_decide.mpr
  constructor
  · intro h b hb
    have hb' : A.att (τ (σ b)) (τ x) = true := by rw [hστ]; exact hb
    obtain ⟨c, hc, hcb⟩ := h (σ b) hb'
    rw [hστ] at hcb
    exact ⟨τ c, hc, hcb⟩
  · intro h b hb
    obtain ⟨c, hc, hcb⟩ := h (τ b) hb
    refine ⟨σ c, ?_, ?_⟩ <;> rw [hστ] <;> assumption

theorem iter_rename (A : AF n) (σ τ : Fin n → Fin n) (hστ : ∀ a, τ (σ a) = a) :
    ∀ k, iter (rename A τ) k = fun x => iter A k (τ x)
  | 0 => rfl
  | k + 1 => by
    show F (rename A τ) (iter (rename A τ) k) = _
    rw [iter_rename A σ τ hστ k, F_rename A σ τ hστ]
    rfl

theorem grounded_rename (A : AF n) (σ τ : Fin n → Fin n) (hστ : ∀ a, τ (σ a) = a) (x : Fin n) :
    grounded (rename A τ) x = grounded A (τ x) := by
  unfold grounded; rw [iter_rename A σ τ hστ]

theorem multi_rename (A : AF n) (σ τ : Fin n → Fin n) (hστ : ∀ a, τ (σ a) = a) (spk : ASet n) (x : Fin n) :
    multi (rename A τ) (fun y => spk (τ y)) x = multi A spk (τ x) := by
  simp [multi, grounded_rename A σ τ hστ]

theorem binary_rename (A : AF n) (σ τ : Fin n → Fin n) (hστ : ∀ a, τ (σ a) = a) (cl : ASet n) :
    binary (rename A τ) (fun y => cl (τ y)) = binary A cl := by
  simp only [binary, grounded_rename A σ τ hστ]
  apply decide_eq_decide.mpr
  constructor
  · rintro ⟨a, h1, h2⟩; exact ⟨τ a, h1, h2⟩
  · rintro ⟨a, h1, h2⟩; exact ⟨σ a, by rw [hστ]; exact h1, by rw [hστ]; exact h2⟩

/-- A framework from a list of testimony edges (attacker, target), in any order and with repetitions. -/
def ofList (l : List (Fin n × Fin n)) : AF n := ⟨fun b a => decide ((b, a) ∈ l)⟩

theorem grounded_ofList_congr (l₁ l₂ : List (Fin n × Fin n)) (h : ∀ e, e ∈ l₁ ↔ e ∈ l₂) :
    grounded (ofList l₁) = grounded (ofList l₂) := by
  have : ofList l₁ = ofList l₂ := by
    simp only [ofList, AF.mk.injEq]
    funext b a
    exact decide_eq_decide.mpr (h (b, a))
  rw [this]

/-! ## Cycles: unique grounded extension, undecided arguments, several complete extensions -/

/-- Two witnesses accusing each other. -/
def twoCycle : AF 2 := ⟨fun b a => decide (b ≠ a)⟩

theorem twoCycle_grounded_empty : grounded twoCycle 0 = false ∧ grounded twoCycle 1 = false := by decide

/-- Neither argument of the even cycle is in the grounded extension or attacked by it: both are undecided. -/
theorem twoCycle_undecided :
    ¬ (∃ c, grounded twoCycle c = true ∧ twoCycle.att c 0 = true) ∧
    ¬ (∃ c, grounded twoCycle c = true ∧ twoCycle.att c 1 = true) := by decide

/-- ∅, {0} and {1} are all complete extensions of the even cycle; only the grounded choice is unique. -/
theorem twoCycle_complete_three :
    Complete twoCycle (fun _ => false) ∧ Complete twoCycle (fun a => decide (a = 0)) ∧
    Complete twoCycle (fun a => decide (a = 1)) := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> first | (intro a b; revert a b; decide) | (funext a; revert a; decide)

/-- A three-cycle: the grounded extension is empty. -/
def threeCycle : AF 3 := ⟨fun b a => decide (a.val = (b.val + 1) % 3)⟩

theorem threeCycle_grounded_empty : ∀ a, grounded threeCycle a = false := by decide

/-- A chain into an even cycle (0 → 1, 1 ↔ 2): the unattacked witness 0 is believed and defeats 1, which makes 2
    believed too; a tail can decide a cycle. -/
def tailCycle : AF 3 := ⟨fun b a => decide ((b.val, a.val) ∈ [(0, 1), (1, 2), (2, 1)])⟩

theorem tailCycle_grounded : grounded tailCycle 0 = true ∧ grounded tailCycle 1 = false ∧
    grounded tailCycle 2 = true := by decide

end PART
