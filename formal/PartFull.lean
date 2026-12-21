import Lean
import PartCore

/-! Executable named PART answers refining the unchanged local semantic core. -/

namespace PART

variable {n : Nat}

/-! ## The executable characteristic function and iteration -/

/-- The characteristic function as a short-circuiting scan over the node range:
`a` is accepted when every attacker `b` is itself attacked by some `c` in `S`. -/
def Fexe (A : AF n) (S : ASet n) : ASet n :=
  let R : List (Fin n) := List.finRange n
  fun a => R.all (fun b => !A.att b a || R.any (fun c => S c && A.att c b))

theorem Fexe_true {A : AF n} {S : ASet n} {a : Fin n} :
    Fexe A S a = true ↔ ∀ b : Fin n, A.att b a = true → ∃ c : Fin n, S c = true ∧ A.att c b = true := by
  constructor
  · intro h b hb
    have hall := List.all_eq_true.mp h b (List.mem_finRange b)
    rw [hb, Bool.not_true, Bool.false_or] at hall
    obtain ⟨c, hc, hcb⟩ := List.any_eq_true.mp hall
    rw [Bool.and_eq_true] at hcb
    exact ⟨c, hcb.1, hcb.2⟩
  · intro h
    refine List.all_eq_true.mpr ?_
    intro b _
    cases hatt : A.att b a with
    | false => simp
    | true =>
        obtain ⟨c, hc1, hc2⟩ := h b hatt
        simp only [Bool.not_true, Bool.false_or]
        exact List.any_eq_true.mpr ⟨c, List.mem_finRange c, by simp [hc1, hc2]⟩

theorem Fexe_eq_F (A : AF n) (S : ASet n) : Fexe A S = F A S := by
  funext a
  have h1 : Fexe A S a = true ↔ ∀ b : Fin n, A.att b a = true → ∃ c : Fin n, S c = true ∧ A.att c b = true := Fexe_true
  have h2 : F A S a = true ↔ ∀ b : Fin n, A.att b a = true → ∃ c : Fin n, S c = true ∧ A.att c b = true := F_true
  cases c1 : Fexe A S a with
  | true =>
      have hp := h1.mp c1
      cases c2 : F A S a with
      | true => rfl
      | false =>
          rw [c2] at h2
          simp only [Bool.false_eq_true, false_iff] at h2
          exact absurd hp h2
  | false =>
      cases c2 : F A S a with
      | true =>
          have hp := h2.mp c2
          rw [c1] at h1
          simp only [Bool.false_eq_true, false_iff] at h1
          exact absurd hp h1
      | false => rfl

/-- The iteration from the empty set, using `Fexe`. -/
def iterX (A : AF n) : Nat → ASet n
  | 0 => fun _ => false
  | k + 1 => Fexe A (iterX A k)

theorem iterX_eq_iter (A : AF n) : ∀ k, iterX A k = iter A k
  | 0 => rfl
  | k + 1 => by
    show Fexe A (iterX A k) = F A (iter A k)
    rw [iterX_eq_iter A k, Fexe_eq_F]

/-- Function equality as a scan over the node range. -/
def same (S T : ASet n) : Bool := (List.finRange n).all (fun a => S a == T a)

theorem same_iff (S T : ASet n) : same S T = true ↔ S = T := by
  constructor
  · intro h
    funext a
    have := List.all_eq_true.mp h a (List.mem_finRange a)
    simpa using this
  · intro h; subst h; simp [same]

def iterFixStep (A : AF n) (S : ASet n) : ASet n :=
  if same (Fexe A S) S then S else Fexe A S

/-- The iteration with early stop: a repeated iterate is final. -/
def iterFixX (A : AF n) : Nat → ASet n
  | 0 => fun _ => false
  | k + 1 => iterFixStep A (iterFixX A k)

theorem iterFixX_eq_iterX (A : AF n) : ∀ k, iterFixX A k = iterX A k
  | 0 => rfl
  | k + 1 => by
    show iterFixStep A (iterFixX A k) = Fexe A (iterX A k)
    rw [iterFixX_eq_iterX A k]
    simp only [iterFixStep]
    by_cases h : same (Fexe A (iterX A k)) (iterX A k) = true
    · rw [ite_eq_left h]
      exact ((same_iff _ _).mp h).symm
    · rw [ite_eq_right h]

/- Functional tabulation is a refinement bridge. The runtime below retains concrete
   vectors because compiler uncurrying can rebuild function-valued tabulations. -/
def materialize (S : ASet n) : ASet n :=
  let values := Array.ofFn S
  fun a => values[a.val]'(by simp [values])

theorem materialize_eq (S : ASet n) : materialize S = S := by
  funext a
  simp [materialize]

def memoAF (A : AF n) : AF n :=
  let values := Array.ofFn (fun b => materialize (A.att b))
  ⟨fun b => values[b.val]'(by simp [values])⟩

theorem memoAF_eq (A : AF n) : memoAF A = A := by
  cases A
  simp [memoAF, materialize_eq]

def Ftable (A : AF n) (S : ASet n) : ASet n :=
  let defeated := materialize (fun b => (List.finRange n).any (fun c => S c && A.att c b))
  materialize (fun a => (List.finRange n).all (fun b => !A.att b a || defeated b))

theorem Ftable_eq (A : AF n) (S : ASet n) : Ftable A S = F A S := by
  rw [Ftable, materialize_eq, materialize_eq]
  exact Fexe_eq_F A S

def tableIter (A : AF n) : Nat → ASet n
  | 0 => materialize (fun _ => false)
  | k + 1 =>
    let S := tableIter A k
    let T := Ftable A S
    if same T S then S else T

theorem tableIter_eq (A : AF n) : ∀ k, tableIter A k = iter A k
  | 0 => materialize_eq _
  | k + 1 => by
    simp only [tableIter, tableIter_eq A k, Ftable_eq]
    split
    · rename_i h
      exact ((same_iff _ _).mp h).symm
    · rfl

/-- Reference iteration with `n` rounds of fuel; the full-answer runtime uses `graphVector`. -/
def decGrounded (A : AF n) : ASet n := tableIter (memoAF A) n

theorem decGrounded_eq (A : AF n) : decGrounded A = grounded A := by
  simp only [decGrounded, memoAF_eq, tableIter_eq, grounded]

/-- Stop evaluating once a fixed point is reached. The fuel bound is still `n`. -/
def runRounds (step : ASet n → ASet n) : Nat → ASet n → ASet n
  | 0, S => S
  | k + 1, S =>
    let T := step S
    if same T S then S else runRounds step k T

theorem runRounds_eq (A : AF n) (step : ASet n → ASet n)
    (hstep : ∀ S, step S = F A S) : ∀ fuel k,
    runRounds step fuel (iter A k) = iter A (k + fuel)
  | 0, k => by simp only [runRounds, Nat.add_zero]
  | fuel + 1, k => by
    rw [runRounds, hstep]
    split
    · rename_i h
      exact (iter_stable_from A ((same_iff _ _).mp h).symm (fuel + 1)).symm
    · change runRounds step fuel (iter A (k + 1)) = _
      rw [runRounds_eq A step hstep fuel (k + 1)]
      congr 1
      omega

/-- Functional presentation of incoming attackers for refinement proofs. -/
def incoming (edges : List (Fin n × Fin n)) : Fin n → List (Fin n) :=
  let rows := Array.ofFn (fun a : Fin n =>
    (edges.filter (fun e => e.2 == a)).map Prod.fst)
  fun a => rows[a.val]'(by simp [rows])

theorem mem_incoming (edges : List (Fin n × Fin n)) (b a : Fin n) :
    b ∈ incoming edges a ↔ (b, a) ∈ edges := by
  simp only [incoming, Array.getElem_ofFn, List.mem_map, List.mem_filter, beq_iff_eq]
  constructor
  · rintro ⟨e, ⟨he, ha⟩, hb⟩
    have heq : e = (b, a) := Prod.ext hb ha
    simpa only [← heq] using he
  · intro h
    exact ⟨(b, a), ⟨h, rfl⟩, rfl⟩

def Fadj (edges : List (Fin n × Fin n)) : ASet n → ASet n :=
  let rows := incoming edges
  fun S =>
    let defeated := materialize (fun b => (rows b).any S)
    materialize (fun a => (rows a).all defeated)

theorem Fadj_eq (edges : List (Fin n × Fin n)) (S : ASet n) :
    Fadj edges S = F (ofList edges) S := by
  funext a
  apply Bool.eq_iff_iff.mpr
  simp only [Fadj, materialize_eq, List.all_eq_true, List.any_eq_true, mem_incoming,
    F_true, ofList, decide_eq_true_iff]
  constructor
  · intro h b hb
    obtain ⟨c, hcb, hc⟩ := h b hb
    exact ⟨c, hc, hcb⟩
  · intro h b hb
    obtain ⟨c, hc, hcb⟩ := h b hb
    exact ⟨c, hcb, hc⟩

/-- Runtime caches are concrete vectors, so compiler uncurrying cannot rebuild them per lookup. -/
def incomingVector (edges : List (Fin n × Fin n)) : Vector (List (Fin n)) n :=
  Vector.ofFn (fun a => (edges.filter (fun e => e.2 == a)).map Prod.fst)

theorem vget_ofFn {α : Type} (f : Fin n → α) (i : Fin n) :
    (Vector.ofFn f).get i = f i := by
  simp [Vector.get]
  apply congrArg f
  apply Fin.ext
  rfl

theorem vget_ofFn_eq {α : Type} (f : Fin n → α) : (Vector.ofFn f).get = f :=
  funext (vget_ofFn f)

theorem incomingVector_get (edges : List (Fin n × Fin n)) (a : Fin n) :
    (incomingVector edges).get a = incoming edges a := by
  simp [incomingVector, vget_ofFn, incoming]

def vectorStep (rows : Vector (List (Fin n)) n) (S : Vector Bool n) : Vector Bool n :=
  let defeated := Vector.ofFn (fun b => (rows.get b).any S.get)
  Vector.ofFn (fun a => (rows.get a).all defeated.get)

theorem vectorStep_eq (edges : List (Fin n × Fin n)) (S : Vector Bool n) :
    (vectorStep (incomingVector edges) S).get = F (ofList edges) S.get := by
  have h : (vectorStep (incomingVector edges) S).get = Fadj edges S.get := by
    funext a
    simp only [vectorStep, vget_ofFn_eq, incomingVector_get, Fadj, materialize_eq]
  exact h.trans (Fadj_eq edges S.get)

def vectorRun (rows : Vector (List (Fin n)) n) : Nat → Vector Bool n → Vector Bool n
  | 0, S => S
  | k + 1, S =>
    let T := vectorStep rows S
    if same T.get S.get then S else vectorRun rows k T

theorem vectorRun_eq (edges : List (Fin n × Fin n)) : ∀ fuel k (S : Vector Bool n),
    S.get = iter (ofList edges) k →
    (vectorRun (incomingVector edges) fuel S).get = iter (ofList edges) (k + fuel)
  | 0, k, S, hS => by simpa only [vectorRun, Nat.add_zero] using hS
  | fuel + 1, k, S, hS => by
    rw [vectorRun]
    split
    · rename_i h
      have hfix : F (ofList edges) (iter (ofList edges) k) = iter (ofList edges) k := by
        have heq := (same_iff _ _).mp h
        simpa only [vectorStep_eq, hS] using heq
      rw [hS]
      exact (iter_stable_from (ofList edges) hfix.symm (fuel + 1)).symm
    · have hT : (vectorStep (incomingVector edges) S).get = iter (ofList edges) (k + 1) := by
        rw [vectorStep_eq, hS]
        rfl
      rw [vectorRun_eq edges fuel (k + 1) _ hT]
      congr 1
      omega

def graphVector (edges : List (Fin n × Fin n)) : Vector Bool n :=
  vectorRun (incomingVector edges) n (Vector.replicate n false)

theorem graphVector_eq (edges : List (Fin n × Fin n)) :
    (graphVector edges).get = grounded (ofList edges) := by
  have hS : (Vector.replicate n false).get = iter (ofList edges) 0 := by
    funext a
    simp [Vector.get, iter]
  simpa only [graphVector, Nat.zero_add, grounded] using vectorRun_eq edges n 0 _ hS

def graphGrounded (edges : List (Fin n × Fin n)) : ASet n := (graphVector edges).get

theorem graphGrounded_eq (edges : List (Fin n × Fin n)) :
    graphGrounded edges = grounded (ofList edges) := graphVector_eq edges

/-! ## The answers over an index-level edge list -/

/-- A puzzle over `Fin n`: a testimony edge list (attacker, target), the speaking witnesses, the claimers. -/
structure Gr (n : Nat) where
  edges : List (Fin n × Fin n)
  speakers : List (Fin n)
  claimers : List (Fin n)

def grAF (g : Gr n) : AF n := ofList g.edges

def spkOf (g : Gr n) : ASet n := fun a => decide (a ∈ g.speakers)

def clOf (g : Gr n) : ASet n := fun a => decide (a ∈ g.claimers)

/-- Multi answer over indices: the grounded speakers, in index order. -/
def decMultiIdx (g : Gr n) : List (Fin n) :=
  let G : Vector Bool n := graphVector g.edges
  (List.finRange n).filter (fun a => G.get a && spkOf g a)

/-- Binary answer over indices: some claimer is in the grounded extension. -/
def decBinaryIdx (g : Gr n) : Bool :=
  let G : Vector Bool n := graphVector g.edges
  g.claimers.any G.get

theorem decMultiIdx_spec (g : Gr n) (a : Fin n) :
    a ∈ decMultiIdx g ↔ a ∈ g.speakers ∧ grounded (grAF g) a = true := by
  simp only [decMultiIdx, List.mem_filter]
  constructor
  · rintro ⟨-, hpred⟩
    rw [Bool.and_eq_true] at hpred
    exact ⟨of_decide_eq_true (by simpa [spkOf] using hpred.2),
      by simpa only [graphVector_eq, grAF] using hpred.1⟩
  · rintro ⟨hspk, hG⟩
    exact ⟨List.mem_finRange a, by
      rw [Bool.and_eq_true, graphVector_eq]
      exact ⟨hG, by simpa [spkOf] using decide_eq_true hspk⟩⟩

theorem decBinaryIdx_spec (g : Gr n) :
    decBinaryIdx g = true ↔ ∃ a, a ∈ g.claimers ∧ grounded (grAF g) a = true := by
  simp only [decBinaryIdx, List.any_eq_true]
  constructor
  · rintro ⟨a, hacl, hG⟩
    exact ⟨a, hacl, by simpa only [graphVector_eq, grAF] using hG⟩
  · rintro ⟨a, hacl, hG⟩
    exact ⟨a, hacl, by simpa only [graphVector_eq, grAF] using hG⟩

theorem eq_decide_of_iff {p : Prop} [Decidable p] {b : Bool} (h : b = true ↔ p) : b = decide p := by
  cases b with
  | true => exact (decide_eq_true (h.mp rfl)).symm
  | false => exact (decide_eq_false (fun hp => Bool.noConfusion (h.mpr hp))).symm

/-- The procedure's binary answer equals the specification's `binary`. -/
theorem decBinaryIdx_eq_binary (g : Gr n) : decBinaryIdx g = binary (grAF g) (clOf g) := by
  refine eq_decide_of_iff ?_
  rw [decBinaryIdx_spec]
  simp only [clOf, decide_eq_true_iff]

/-- The procedure's multi answer equals the specification's `multi`. -/
theorem decMultiIdx_eq_multi (g : Gr n) (a : Fin n) :
    a ∈ decMultiIdx g ↔ multi (grAF g) (spkOf g) a = true := by
  rw [decMultiIdx_spec]
  simp only [multi, spkOf, Bool.and_eq_true, decide_eq_true_iff]
  exact ⟨fun h => ⟨h.2, h.1⟩, fun h => ⟨h.2, h.1⟩⟩

/-! ## Invariance: edge, speaker and claimer list order and repetitions -/

theorem any_congr {α : Type} {p : α → Bool} {l₁ l₂ : List α}
    (h : ∀ a, a ∈ l₁ ↔ a ∈ l₂) : l₁.any p = l₂.any p := by
  cases c1 : l₁.any p with
  | true =>
      obtain ⟨a, ha, hp⟩ := List.any_eq_true.mp c1
      exact (List.any_eq_true.mpr ⟨a, (h a).mp ha, hp⟩).symm
  | false =>
      have hc' : ¬ (l₂.any p = true) := by
        intro hb
        obtain ⟨a, ha, hp⟩ := List.any_eq_true.mp hb
        exact absurd (List.any_eq_true.mpr ⟨a, (h a).mpr ha, hp⟩) (by simp [c1])
      cases c2 : l₂.any p with
      | true => exact absurd c2 hc'
      | false => rfl

theorem decMultiIdx_congr (g₁ g₂ : Gr n)
    (he : ∀ e : Fin n × Fin n, e ∈ g₁.edges ↔ e ∈ g₂.edges)
    (hs : ∀ a : Fin n, a ∈ g₁.speakers ↔ a ∈ g₂.speakers) :
    decMultiIdx g₁ = decMultiIdx g₂ := by
  have hAF : ofList g₁.edges = ofList g₂.edges := by
    simp only [ofList, AF.mk.injEq]
    funext b a
    exact decide_eq_decide.mpr (he (b, a))
  simp only [decMultiIdx, graphVector_eq, hAF]
  have hspk : spkOf g₁ = spkOf g₂ := by
    funext a
    simp only [spkOf]
    exact decide_eq_decide.mpr (hs a)
  rw [hspk]

theorem decBinaryIdx_congr (g₁ g₂ : Gr n)
    (he : ∀ e : Fin n × Fin n, e ∈ g₁.edges ↔ e ∈ g₂.edges)
    (hc : ∀ a : Fin n, a ∈ g₁.claimers ↔ a ∈ g₂.claimers) :
    decBinaryIdx g₁ = decBinaryIdx g₂ := by
  have hAF : ofList g₁.edges = ofList g₂.edges := by
    simp only [ofList, AF.mk.injEq]
    funext b a
    exact decide_eq_decide.mpr (he (b, a))
  simp only [decBinaryIdx, graphVector_eq, hAF]
  exact any_congr hc

/-! ## Invariance: renaming -/

/-- The graph renamed by `σ` (with inverse `τ`): new node `x` is old node `τ x`. -/
def renameGr (σ : Fin n → Fin n) (g : Gr n) : Gr n where
  edges := g.edges.map (fun e => (σ e.1, σ e.2))
  speakers := g.speakers.map σ
  claimers := g.claimers.map σ

theorem mem_map_sigma {σ τ : Fin n → Fin n} (h1 : ∀ a, τ (σ a) = a) (h2 : ∀ a, σ (τ a) = a)
    {l : List (Fin n)} {x : Fin n} : x ∈ l.map σ ↔ τ x ∈ l := by
  simp only [List.mem_map]
  constructor
  · rintro ⟨y, hy, rfl⟩
    rw [h1 y]
    exact hy
  · intro h
    exact ⟨τ x, h, h2 x⟩

theorem grAF_rename (σ τ : Fin n → Fin n) (h1 : ∀ a, τ (σ a) = a) (h2 : ∀ a, σ (τ a) = a)
    (g : Gr n) : grAF (renameGr σ g) = rename (grAF g) τ := by
  simp only [grAF, renameGr, rename, ofList, AF.mk.injEq]
  funext x y
  apply decide_eq_decide.mpr
  constructor
  · intro h
    obtain ⟨e, he, heq⟩ := List.mem_map.mp h
    have hx : σ e.1 = x := congrArg Prod.fst heq
    have hy : σ e.2 = y := congrArg Prod.snd heq
    rw [← hx, ← hy, h1 e.1, h1 e.2]
    exact he
  · intro h
    refine List.mem_map.mpr ⟨(τ x, τ y), h, ?_⟩
    show (σ (τ x), σ (τ y)) = (x, y)
    rw [h2 x, h2 y]

theorem decMultiIdx_rename (σ τ : Fin n → Fin n) (h1 : ∀ a, τ (σ a) = a) (h2 : ∀ a, σ (τ a) = a)
    (g : Gr n) (x : Fin n) : x ∈ decMultiIdx (renameGr σ g) ↔ τ x ∈ decMultiIdx g := by
  rw [decMultiIdx_spec, decMultiIdx_spec]
  constructor
  · rintro ⟨hspk, hG⟩
    rw [grAF_rename σ τ h1 h2 g, grounded_rename (grAF g) σ τ h1 x] at hG
    exact ⟨mem_map_sigma h1 h2 |>.mp hspk, hG⟩
  · rintro ⟨hspk, hG⟩
    refine ⟨mem_map_sigma h1 h2 |>.mpr hspk, ?_⟩
    rw [grAF_rename σ τ h1 h2 g, grounded_rename (grAF g) σ τ h1 x]
    exact hG

theorem bool_eq_of_iff {p : Prop} {b₁ b₂ : Bool} (h₁ : b₁ = true ↔ p) (h₂ : b₂ = true ↔ p) : b₁ = b₂ := by
  cases c1 : b₁ <;> cases c2 : b₂ <;> simp_all

theorem decBinaryIdx_rename (σ τ : Fin n → Fin n) (h1 : ∀ a, τ (σ a) = a) (h2 : ∀ a, σ (τ a) = a)
    (g : Gr n) : decBinaryIdx (renameGr σ g) = decBinaryIdx g := by
  refine bool_eq_of_iff (decBinaryIdx_spec _) ?_
  rw [decBinaryIdx_spec]
  constructor
  · rintro ⟨c, hc, hG⟩
    refine ⟨σ c, List.mem_map.mpr ⟨c, hc, rfl⟩, ?_⟩
    rw [grAF_rename σ τ h1 h2 g, grounded_rename (grAF g) σ τ h1, h1 c]
    exact hG
  · rintro ⟨a, ha, hG⟩
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp ha
    rw [grAF_rename σ τ h1 h2 g, grounded_rename (grAF g) σ τ h1, h1 c] at hG
    exact ⟨c, hc, hG⟩

/-! ## The answer over names -/

/-- A puzzle in raw names: testimony edges (attacker, target), the speaking witnesses, the claimers. -/
structure Inp where
  edges : List (String × String)
  speakers : List String
  claimers : List String

/-- Deduplication (the last occurrence of a name is kept). -/
def nub : List String → List String
  | [] => []
  | s :: t =>
    let r := nub t
    if s ∈ r then r else s :: r

theorem mem_nub {l : List String} {s : String} : s ∈ nub l ↔ s ∈ l := by
  induction l with
  | nil => simp [nub]
  | cons x t ih =>
    by_cases hx : x ∈ nub t
    · simp only [nub, ite_eq_left hx, List.mem_cons]
      constructor
      · intro h; exact Or.inr (ih.mp h)
      · rintro (rfl | h)
        · exact hx
        · exact ih.mpr h
    · simp only [nub, ite_eq_right hx, List.mem_cons]
      constructor
      · rintro (rfl | h)
        · exact Or.inl rfl
        · exact Or.inr (ih.mp h)
      · rintro (rfl | h)
        · exact Or.inl rfl
        · exact Or.inr (ih.mpr h)

theorem nodup_nub (l : List String) : (nub l).Nodup := by
  induction l with
  | nil => simp [nub]
  | cons x t ih =>
    by_cases hx : x ∈ nub t
    · simp only [nub, ite_eq_left hx]; exact ih
    · simp only [nub, ite_eq_right hx]
      exact List.nodup_cons.mpr ⟨hx, ih⟩

def endpoints : List (String × String) → List String
  | [] => []
  | (b, a) :: t => b :: a :: endpoints t

theorem mem_endpoints {l : List (String × String)} {s : String} :
    s ∈ endpoints l ↔ ∃ e ∈ l, e.1 = s ∨ e.2 = s := by
  induction l with
  | nil => simp [endpoints]
  | cons e t ih =>
    obtain ⟨b, a⟩ := e
    simp only [endpoints, List.mem_cons]
    constructor
    · rintro (h | h | h)
      · exact ⟨(b, a), Or.inl rfl, Or.inl h.symm⟩
      · exact ⟨(b, a), Or.inl rfl, Or.inr h.symm⟩
      · obtain ⟨e', he', hs⟩ := ih.mp h
        exact ⟨e', Or.inr he', hs⟩
    · rintro ⟨e', he', hs⟩
      rcases he' with he | he
      · subst he
        rcases hs with h | h
        · exact Or.inl h.symm
        · exact Or.inr (Or.inl h.symm)
      · exact Or.inr (Or.inr (ih.mpr ⟨e', he, hs⟩))

/-- The nodes of the name-level framework: the speakers plus the edge endpoints. -/
def nodesOf (inp : Inp) : List String := nub (inp.speakers ++ endpoints inp.edges)

theorem mem_nodesOf {inp : Inp} {s : String} :
    s ∈ nodesOf inp ↔ s ∈ inp.speakers ∨ ∃ e ∈ inp.edges, e.1 = s ∨ e.2 = s := by
  rw [nodesOf, mem_nub, List.mem_append, mem_endpoints]

/-- The first index of a name in a list of names. -/
def findName : List String → String → Option Nat
  | [], _ => none
  | x :: t, s => if x = s then some 0 else (findName t s).map (· + 1)

theorem findName_lt : ∀ {l : List String} {s : String} {k : Nat}, findName l s = some k → k < l.length
  | [], _, _, h => by simp [findName] at h
  | x :: t, s, k, h => by
    by_cases hx : x = s
    · simp [findName, hx] at h; subst h; simp
    · simp only [findName, ite_eq_right hx] at h
      obtain ⟨k', hk, hkk⟩ := Option.map_eq_some_iff.mp h
      have ih := findName_lt (l := t) (s := s) (k := k') hk
      have hlen : (x :: t).length = t.length + 1 := rfl
      omega

theorem findName_get {l : List String} {s : String} {k : Nat} (h : findName l s = some k)
    (hlt : k < l.length) : l[k] = s := by
  induction l generalizing k with
  | nil => simp at hlt
  | cons x t ih =>
    by_cases hx : x = s
    · simp only [findName, ite_eq_left hx] at h
      injection h with hk
      subst hk
      exact hx
    · simp only [findName, ite_eq_right hx] at h
      obtain ⟨k', hk, hkk⟩ := Option.map_eq_some_iff.mp h
      have hkl : k = k' + 1 := by omega
      subst hkl
      have hlt' : k' < t.length := by
        have : (x :: t).length = t.length + 1 := rfl
        omega
      rw [List.getElem_cons_succ x t k' (by omega)]
      exact ih hk hlt'

theorem findName_mem {l : List String} {s : String} (h : s ∈ l) : ∃ k, findName l s = some k := by
  induction l with
  | nil => cases h
  | cons x t ih =>
    by_cases hx : x = s
    · exact ⟨0, by simp [findName, hx]⟩
    · rcases List.mem_cons.mp h with rfl | h'
      · exact absurd rfl hx
      · obtain ⟨k, hk⟩ := ih h'
        refine ⟨k + 1, ?_⟩
        simp only [findName, ite_eq_right hx]
        rw [hk]
        simp


def finOf? (n : Nat) (k : Nat) : Option (Fin n) := if h : k < n then some ⟨k, h⟩ else none

def nameIdxOf (nodes : List String) (s : String) : Option (Fin nodes.length) :=
  (findName nodes s).bind (finOf? nodes.length)

theorem nameIdxOf_spec {nodes : List String} {s : String} {i : Fin nodes.length}
    (h : nameIdxOf nodes s = some i) : nodes[i] = s := by
  have h' : (findName nodes s).bind (finOf? nodes.length) = some i := h
  obtain ⟨k, hk, hkfin⟩ := Option.bind_eq_some_iff.mp h'
  have hkv : k = i.val := by
    have h2 : (if h : k < nodes.length then some ⟨k, h⟩ else none) = some i := hkfin
    rw [dite_eq_left (findName_lt hk)] at h2
    injection h2 with h2'
    exact congrArg Fin.val h2'
  subst hkv
  exact findName_get hk i.isLt

theorem nameIdxOf_of_mem {nodes : List String} {s : String} (h : s ∈ nodes) :
    ∃ i : Fin nodes.length, nameIdxOf nodes s = some i := by
  obtain ⟨k, hk⟩ := findName_mem h
  refine ⟨⟨k, findName_lt hk⟩, ?_⟩
  show (findName nodes s).bind (finOf? nodes.length) = some ⟨k, findName_lt hk⟩
  rw [hk]
  exact dite_eq_left (findName_lt hk)

/-- Total map of an `Option`-valued function over a list. -/
def mapOpt {α β : Type} (f : α → Option β) : List α → Option (List β)
  | [] => some []
  | x :: t =>
    match f x, mapOpt f t with
    | some y, some ys => some (y :: ys)
    | _, _ => none

theorem mapOpt_some {α β : Type} {f : α → Option β} (l : List α) :
    ∀ {r : List β}, mapOpt f l = some r → ∀ i, i ∈ r ↔ ∃ x ∈ l, f x = some i := by
  induction l with
  | nil =>
    intro r h i
    cases r with
    | nil =>
      constructor
      · intro hn; cases hn
      · rintro ⟨x, hx, _⟩; cases hx
    | cons y ys => simp [mapOpt] at h
  | cons x t ih =>
    intro r h i
    simp only [mapOpt] at h
    cases fx : f x with
    | none => rw [fx] at h; simp at h
    | some y' =>
      cases mt : mapOpt f t with
      | none => simp only [fx, mt] at h; simp at h
      | some ys' =>
        simp only [fx, mt] at h
        injection h with hval
        cases r with
        | nil => simp at hval
        | cons y ys =>
          injection hval with hy hys
          subst hy; subst hys
          simp only [List.mem_cons]
          constructor
          · rintro (rfl | him)
            · exact ⟨x, Or.inl rfl, fx⟩
            · obtain ⟨x', hx', hx'f⟩ := (ih mt i).mp him
              exact ⟨x', Or.inr hx', hx'f⟩
          · rintro ⟨x', hx' | hx't, hx'f⟩
            · rw [hx'] at hx'f
              have hq : some i = f x := hx'f.symm
              rw [fx] at hq
              injection hq with hq'
              exact Or.inl hq'
            · exact Or.inr ((ih mt i).mpr ⟨x', hx't, hx'f⟩)

theorem mapOpt_all_some {α β : Type} (f : α → Option β) :
    ∀ (l : List α), (∀ x ∈ l, ∃ y, f x = some y) → ∃ r, mapOpt f l = some r
  | [], _ => ⟨[], rfl⟩
  | x :: t, h => by
    obtain ⟨y, hy⟩ := h x (List.mem_cons_self)
    obtain ⟨ys, hys⟩ := mapOpt_all_some f t (fun z hz => h z (List.mem_cons_of_mem _ hz))
    refine ⟨y :: ys, ?_⟩
    simp only [mapOpt, hy, hys]

def edgeIdx (nodes : List String) (e : String × String) :
    Option (Fin nodes.length × Fin nodes.length) :=
  (nameIdxOf nodes e.1).bind (fun b => (nameIdxOf nodes e.2).map (fun a => (b, a)))

theorem edgeIdx_both {nodes : List String} {b a : String} {ib ia : Fin nodes.length}
    (hb : nameIdxOf nodes b = some ib) (ha : nameIdxOf nodes a = some ia) :
    edgeIdx nodes (b, a) = some (ib, ia) := by
  show (nameIdxOf nodes b).bind (fun b' => (nameIdxOf nodes a).map (fun a' => (b', a'))) = some (ib, ia)
  rw [hb, ha]
  simp

def edgesIdx (inp : Inp) : List (Fin (nodesOf inp).length × Fin (nodesOf inp).length) :=
  (mapOpt (edgeIdx (nodesOf inp)) inp.edges).getD []

def speakersIdx (inp : Inp) : List (Fin (nodesOf inp).length) :=
  (mapOpt (nameIdxOf (nodesOf inp)) inp.speakers).getD []

theorem edgesIdx_eq (inp : Inp) :
    ∃ l, mapOpt (edgeIdx (nodesOf inp)) inp.edges = some l ∧ edgesIdx inp = l := by
  have h : ∀ e ∈ inp.edges, ∃ y, edgeIdx (nodesOf inp) e = some y := by
    intro e he
    obtain ⟨b, a⟩ := e
    have hb : b ∈ nodesOf inp := mem_nodesOf.mpr (Or.inr ⟨(b, a), he, Or.inl rfl⟩)
    have ha : a ∈ nodesOf inp := mem_nodesOf.mpr (Or.inr ⟨(b, a), he, Or.inr rfl⟩)
    obtain ⟨ib, hib⟩ := nameIdxOf_of_mem hb
    obtain ⟨ia, hia⟩ := nameIdxOf_of_mem ha
    exact ⟨(ib, ia), edgeIdx_both hib hia⟩
  obtain ⟨l, hl⟩ := mapOpt_all_some _ inp.edges h
  exact ⟨l, hl, by simp [edgesIdx, hl]⟩

theorem speakersIdx_eq (inp : Inp) :
    ∃ l, mapOpt (nameIdxOf (nodesOf inp)) inp.speakers = some l ∧ speakersIdx inp = l := by
  have h : ∀ s ∈ inp.speakers, ∃ y, nameIdxOf (nodesOf inp) s = some y :=
    fun s hs => nameIdxOf_of_mem (mem_nodesOf.mpr (Or.inl hs))
  obtain ⟨l, hl⟩ := mapOpt_all_some _ inp.speakers h
  exact ⟨l, hl, by simp [speakersIdx, hl]⟩

theorem mem_speakersIdx {inp : Inp} {i : Fin (nodesOf inp).length} :
    i ∈ speakersIdx inp ↔ ∃ s ∈ inp.speakers, nameIdxOf (nodesOf inp) s = some i := by
  obtain ⟨l, hl, hl2⟩ := speakersIdx_eq inp
  rw [hl2]
  exact mapOpt_some (l := inp.speakers) (r := l) hl i

/-- The full answer from names: believed speakers sorted by name, and the binary answer. -/
def answerOf (nodes : List String) (g : Gr nodes.length) (cl : List String) : List String × Bool :=
  let G : Vector Bool nodes.length := graphVector g.edges
  ( List.mergeSort ((decMultiIdx g).map (fun i => nodes[i])) (fun x y => decide (x ≤ y)),
    cl.any (fun c => match nameIdxOf nodes c with
      | some i => G.get i
      | none => false) )

def answer (inp : Inp) : List String × Bool :=
  answerOf (nodesOf inp) ⟨edgesIdx inp, speakersIdx inp, []⟩ inp.claimers

theorem mem_mergeSort {l : List String} {s : String} :
    s ∈ List.mergeSort l (fun x y => decide (x ≤ y)) ↔ s ∈ l :=
  List.Perm.mem_iff (List.mergeSort_perm l _)

/-- The name-level multi answer: exactly the speakers whose node is in the grounded extension of
the framework given by the edge list. -/
theorem answer_multi_spec (inp : Inp) (s : String) :
    s ∈ (answer inp).1 ↔
      s ∈ inp.speakers ∧ ∃ i : Fin (nodesOf inp).length,
        nameIdxOf (nodesOf inp) s = some i ∧ grounded (ofList (edgesIdx inp)) i = true := by
  constructor
  · intro h
    have h1 : s ∈ (decMultiIdx ⟨edgesIdx inp, speakersIdx inp, []⟩).map
        (fun i => (nodesOf inp)[i]) := mem_mergeSort.mp h
    obtain ⟨i, himem, hnode⟩ := List.mem_map.mp h1
    obtain ⟨hspkIdx, hG⟩ := decMultiIdx_spec _ i |>.mp himem
    obtain ⟨sp, hspk, hspIdx⟩ := mem_speakersIdx.mp hspkIdx
    have hnodes : (nodesOf inp)[i] = sp := nameIdxOf_spec hspIdx
    have hs : sp = s := by rw [← hnode, hnodes]
    exact ⟨hs ▸ hspk, i, hs ▸ hspIdx, hG⟩
  · rintro ⟨hspk, i, hi, hG⟩
    have himem : i ∈ decMultiIdx ⟨edgesIdx inp, speakersIdx inp, []⟩ :=
      decMultiIdx_spec _ i |>.mpr ⟨mem_speakersIdx.mpr ⟨s, hspk, hi⟩, hG⟩
    exact mem_mergeSort.mpr (List.mem_map.mpr ⟨i, himem, nameIdxOf_spec hi⟩)

/-- The name-level binary answer: yes iff some claimer's node is in the grounded extension. -/
theorem answer_binary_spec (inp : Inp) :
    (answer inp).2 = true ↔
      ∃ c ∈ inp.claimers, ∃ i : Fin (nodesOf inp).length,
        nameIdxOf (nodesOf inp) c = some i ∧ grounded (ofList (edgesIdx inp)) i = true := by
  simp only [answer, answerOf, List.any_eq_true]
  constructor
  · rintro ⟨c, hc, hmatch⟩
    cases hi : (nameIdxOf (nodesOf inp) c) with
    | none => simp only [hi] at hmatch; simp at hmatch
    | some i =>
      simp only [hi] at hmatch
      rw [graphVector_eq] at hmatch
      exact ⟨c, hc, i, hi, hmatch⟩
  · rintro ⟨c, hc, i, hi, hG⟩
    refine ⟨c, hc, ?_⟩
    simp only [hi]
    rw [graphVector_eq]
    exact hG

/-! ## Transport between independent finite enumerations -/

theorem F_iso {m : Nat} (A : AF n) (B : AF m)
    (σ : Fin n → Fin m) (τ : Fin m → Fin n)
    (h1 : ∀ a, τ (σ a) = a)
    (hatt : ∀ b a, B.att b a = A.att (τ b) (τ a)) (S : ASet n) :
    F B (fun b => S (τ b)) = fun b => F A S (τ b) := by
  funext x
  simp only [F, hatt]
  apply decide_eq_decide.mpr
  constructor
  · intro h b hb
    have hb' : A.att (τ (σ b)) (τ x) = true := by rw [h1]; exact hb
    obtain ⟨c, hc, hcb⟩ := h (σ b) hb'
    rw [h1] at hcb
    exact ⟨τ c, hc, hcb⟩
  · intro h b hb
    obtain ⟨c, hc, hcb⟩ := h (τ b) hb
    refine ⟨σ c, ?_, ?_⟩ <;> rw [h1] <;> assumption

/-- The least fixed point is independent of the finite enumeration, including its size. -/
theorem grounded_iso {m : Nat} (A : AF n) (B : AF m)
    (σ : Fin n → Fin m) (τ : Fin m → Fin n)
    (h1 : ∀ a, τ (σ a) = a) (h2 : ∀ b, σ (τ b) = b)
    (hatt : ∀ b a, B.att b a = A.att (τ b) (τ a)) (b : Fin m) :
    grounded B b = grounded A (τ b) := by
  have hfix : F B (fun b => grounded A (τ b)) = (fun b => grounded A (τ b)) := by
    rw [F_iso A B σ τ h1 hatt]
    simp only [grounded_fixed]
  have hback : ∀ b a, A.att b a = B.att (σ b) (σ a) := by
    intro b a
    rw [hatt, h1, h1]
  have hleast : ∀ T, F B T = T → Sub (fun b => grounded A (τ b)) T := by
    intro T hT b hb
    have hTback : F A (fun a => T (σ a)) = (fun a => T (σ a)) := by
      rw [F_iso B A τ σ h2 hback]
      simp only [hT]
    have ht := grounded_least A hTback (τ b) hb
    simpa only [h2] using ht
  exact (congrFun (lfp_unique B hfix hleast) b).symm

theorem nodes_nodup (inp : Inp) : (nodesOf inp).Nodup := nodup_nub _

theorem node_injective (inp : Inp) {i j : Fin (nodesOf inp).length}
    (h : (nodesOf inp)[i] = (nodesOf inp)[j]) : i = j := by
  exact Fin.ext ((nodes_nodup inp).getElem_inj.mp h)

theorem nameIdxOf_of_get (inp : Inp) (i : Fin (nodesOf inp).length) :
    nameIdxOf (nodesOf inp) (nodesOf inp)[i] = some i := by
  obtain ⟨j, hj⟩ := nameIdxOf_of_mem (List.getElem_mem i.isLt)
  have hij : j = i := node_injective inp (nameIdxOf_spec hj)
  exact hj.trans (congrArg some hij)

theorem edgeIdx_spec {nodes : List String} {e : String × String}
    {i j : Fin nodes.length} :
    edgeIdx nodes e = some (i, j) ↔
      nameIdxOf nodes e.1 = some i ∧ nameIdxOf nodes e.2 = some j := by
  simp only [edgeIdx, Option.bind_eq_some_iff, Option.map_eq_some_iff]
  constructor
  · rintro ⟨b, hb, a, ha, he⟩
    cases he
    exact ⟨hb, ha⟩
  · rintro ⟨hi, hj⟩
    exact ⟨i, hi, j, hj, rfl⟩

/-- No edge is introduced or lost by the named-to-indexed representation. -/
theorem mem_edgesIdx (inp : Inp) (i j : Fin (nodesOf inp).length) :
    (i, j) ∈ edgesIdx inp ↔ ((nodesOf inp)[i], (nodesOf inp)[j]) ∈ inp.edges := by
  obtain ⟨l, hl, hl2⟩ := edgesIdx_eq inp
  rw [hl2, mapOpt_some inp.edges hl (i, j)]
  constructor
  · rintro ⟨e, he, hidx⟩
    obtain ⟨hi, hj⟩ := edgeIdx_spec.mp hidx
    have heq : e = ((nodesOf inp)[i], (nodesOf inp)[j]) :=
      Prod.ext (nameIdxOf_spec hi).symm (nameIdxOf_spec hj).symm
    simpa only [← heq] using he
  · intro he
    exact ⟨_, he, edgeIdx_spec.mpr ⟨nameIdxOf_of_get inp i, nameIdxOf_of_get inp j⟩⟩

def namedGrounded (inp : Inp) (s : String) : Bool :=
  match nameIdxOf (nodesOf inp) s with
  | some i => grounded (ofList (edgesIdx inp)) i
  | none => false

theorem namedGrounded_true (inp : Inp) (s : String) :
    namedGrounded inp s = true ↔ ∃ i : Fin (nodesOf inp).length,
      nameIdxOf (nodesOf inp) s = some i ∧ grounded (ofList (edgesIdx inp)) i = true := by
  simp only [namedGrounded]
  cases hi : nameIdxOf (nodesOf inp) s <;> simp

theorem namedGrounded_get (inp : Inp) (i : Fin (nodesOf inp).length) :
    namedGrounded inp (nodesOf inp)[i] = grounded (ofList (edgesIdx inp)) i := by
  simp only [namedGrounded, nameIdxOf_of_get]

noncomputable def nodeLookup (inp : Inp) (s : String) (h : s ∈ nodesOf inp) :
    Fin (nodesOf inp).length := Classical.choose (nameIdxOf_of_mem h)

theorem nodeLookup_get (inp : Inp) (s : String) (h : s ∈ nodesOf inp) :
    (nodesOf inp)[nodeLookup inp s h] = s :=
  nameIdxOf_spec (Classical.choose_spec (nameIdxOf_of_mem h))

theorem namedGrounded_absent (inp : Inp) (s : String) (h : s ∉ nodesOf inp) :
    namedGrounded inp s = false := by
  simp only [namedGrounded]
  cases hi : nameIdxOf (nodesOf inp) s with
  | none => rfl
  | some i => exact False.elim (h (nameIdxOf_spec hi ▸ List.getElem_mem i.isLt))

/-- Renaming may change both enumeration order and the type of its indices. -/
theorem namedGrounded_iso (inp out : Inp) (f g : String → String)
    (h1 : ∀ s, g (f s) = s) (h2 : ∀ s, f (g s) = s)
    (hn : ∀ s, s ∈ nodesOf out ↔ g s ∈ nodesOf inp)
    (he : ∀ b a, (b, a) ∈ out.edges ↔ (g b, g a) ∈ inp.edges) (s : String) :
    namedGrounded out s = namedGrounded inp (g s) := by
  let σ : Fin (nodesOf inp).length → Fin (nodesOf out).length := fun i =>
    nodeLookup out (f (nodesOf inp)[i]) ((hn _).mpr (by rw [h1]; exact List.getElem_mem i.isLt))
  let τ : Fin (nodesOf out).length → Fin (nodesOf inp).length := fun j =>
    nodeLookup inp (g (nodesOf out)[j]) ((hn _).mp (List.getElem_mem j.isLt))
  have hσ : ∀ i, (nodesOf out)[σ i] = f (nodesOf inp)[i] := fun i => nodeLookup_get ..
  have hτ : ∀ j, (nodesOf inp)[τ j] = g (nodesOf out)[j] := fun j => nodeLookup_get ..
  have hi1 : ∀ i, τ (σ i) = i := by
    intro i
    apply node_injective inp
    rw [hτ, hσ, h1]
  have hi2 : ∀ j, σ (τ j) = j := by
    intro j
    apply node_injective out
    rw [hσ, hτ, h2]
  have hat : ∀ b a, (ofList (edgesIdx out)).att b a = (ofList (edgesIdx inp)).att (τ b) (τ a) := by
    intro b a
    apply decide_eq_decide.mpr
    rw [mem_edgesIdx, mem_edgesIdx, hτ, hτ]
    exact he _ _
  by_cases hs : s ∈ nodesOf out
  · let j := nodeLookup out s hs
    have hj : (nodesOf out)[j] = s := nodeLookup_get ..
    have htj : (nodesOf inp)[τ j] = g s := by rw [hτ, hj]
    calc
      namedGrounded out s = namedGrounded out (nodesOf out)[j] := congrArg (namedGrounded out) hj.symm
      _ = grounded (ofList (edgesIdx out)) j := namedGrounded_get out j
      _ = grounded (ofList (edgesIdx inp)) (τ j) := grounded_iso _ _ σ τ hi1 hi2 hat j
      _ = namedGrounded inp (nodesOf inp)[τ j] := (namedGrounded_get inp (τ j)).symm
      _ = namedGrounded inp (g s) := congrArg (namedGrounded inp) htj
  · rw [namedGrounded_absent out s hs, namedGrounded_absent inp (g s) (fun h => hs ((hn s).mpr h))]

/-! ## Canonical sorted answers, order and name invariance -/

def sortNames (l : List String) : List String := l.mergeSort (fun a b => decide (a ≤ b))

theorem sortNames_sorted (l : List String) : (sortNames l).Pairwise (· ≤ ·) := by
  have ht : ∀ a b c : String, decide (a ≤ b) = true → decide (b ≤ c) = true →
      decide (a ≤ c) = true := by
    intro a b c hab hbc
    exact decide_eq_true (String.le_trans (of_decide_eq_true hab) (of_decide_eq_true hbc))
  have hall : ∀ a b : String, (decide (a ≤ b) || decide (b ≤ a)) = true := by
    intro a b
    rcases String.le_total a b with h | h <;> simp [h]
  simpa only [sortNames, decide_eq_true_eq] using List.pairwise_mergeSort ht hall l

theorem nodup_map_inj {α β : Type} (f : α → β) (hinj : ∀ a b, f a = f b → a = b)
    (l : List α) (hl : l.Nodup) : (l.map f).Nodup := by
  exact List.Pairwise.map f (fun a b hab heq => hab (hinj a b heq)) hl

theorem answer_sorted (inp : Inp) : (answer inp).1.Pairwise (· ≤ ·) :=
  sortNames_sorted _

theorem answer_nodup (inp : Inp) : (answer inp).1.Nodup := by
  apply (List.mergeSort_perm _ _).nodup_iff.mpr
  apply nodup_map_inj (fun i : Fin (nodesOf inp).length => (nodesOf inp)[i])
  · intro a b h
    exact node_injective inp h
  · exact List.Pairwise.filter _ (List.nodup_finRange _)

theorem sorted_eq_of_members {l r : List String} (hl : l.Pairwise (· ≤ ·))
    (hr : r.Pairwise (· ≤ ·)) (hnl : l.Nodup) (hnr : r.Nodup)
    (hm : ∀ s, s ∈ l ↔ s ∈ r) : l = r := by
  exact List.Perm.eq_of_pairwise (fun _ _ _ _ hab hba => String.le_antisymm hab hba)
    hl hr ((List.perm_ext_iff_of_nodup hnl hnr).mpr hm)

theorem answer_multi_named (inp : Inp) (s : String) :
    s ∈ (answer inp).1 ↔ s ∈ inp.speakers ∧ namedGrounded inp s = true := by
  rw [answer_multi_spec, namedGrounded_true]

theorem answer_binary_named (inp : Inp) :
    (answer inp).2 = true ↔ ∃ s ∈ inp.claimers, namedGrounded inp s = true := by
  simp only [answer_binary_spec, namedGrounded_true]

/-- The non-executable name-level specification uses the original grounded extension. -/
def specAnswer (inp : Inp) : List String × Bool :=
  (sortNames ((nub inp.speakers).filter (namedGrounded inp)), inp.claimers.any (namedGrounded inp))

/-- Exact equality of the executable full answer and the name-level specification. -/
theorem answer_eq_spec (inp : Inp) : answer inp = specAnswer inp := by
  apply Prod.ext
  · apply sorted_eq_of_members (answer_sorted _) (sortNames_sorted _) (answer_nodup _)
    · exact (List.mergeSort_perm _ _).nodup_iff.mpr (List.Pairwise.filter _ (nodup_nub _))
    · intro s
      simp only [sortNames, mem_mergeSort, List.mem_filter, mem_nub, answer_multi_named]
  · apply bool_eq_of_iff (answer_binary_named _)
    simp only [specAnswer, List.any_eq_true]

/-- On witness-only claimer inputs the binary answer is exactly the Python decoder's
    intersection of claimers with the believed speaking witnesses. -/
theorem answer_binary_believed (inp : Inp)
    (hc : ∀ c ∈ inp.claimers, c ∈ inp.speakers) :
    (answer inp).2 = true ↔ ∃ c ∈ inp.claimers, c ∈ (answer inp).1 := by
  rw [answer_binary_named]
  constructor
  · rintro ⟨c, hcl, hG⟩
    exact ⟨c, hcl, (answer_multi_named inp c).mpr ⟨hc c hcl, hG⟩⟩
  · rintro ⟨c, hcl, hmulti⟩
    exact ⟨c, hcl, ((answer_multi_named inp c).mp hmulti).2⟩

theorem nodes_congr (inp out : Inp)
    (hs : ∀ s, s ∈ out.speakers ↔ s ∈ inp.speakers)
    (he : ∀ e, e ∈ out.edges ↔ e ∈ inp.edges) :
    ∀ s, s ∈ nodesOf out ↔ s ∈ nodesOf inp := by
  intro s
  simp only [mem_nodesOf, hs]
  constructor
  · rintro (h | ⟨e, he', hr⟩)
    · exact Or.inl h
    · exact Or.inr ⟨e, (he e).mp he', hr⟩
  · rintro (h | ⟨e, he', hr⟩)
    · exact Or.inl h
    · exact Or.inr ⟨e, (he e).mpr he', hr⟩

/-- Exact full-answer equality under input list reordering and repetition. -/
theorem answer_order (inp out : Inp)
    (hs : ∀ s, s ∈ out.speakers ↔ s ∈ inp.speakers)
    (he : ∀ e, e ∈ out.edges ↔ e ∈ inp.edges)
    (hc : ∀ s, s ∈ out.claimers ↔ s ∈ inp.claimers) : answer out = answer inp := by
  have hg : ∀ s, namedGrounded out s = namedGrounded inp s :=
    namedGrounded_iso inp out id id (fun _ => rfl) (fun _ => rfl)
      (nodes_congr inp out hs he) (fun b a => he (b, a))
  apply Prod.ext
  · apply sorted_eq_of_members (answer_sorted out) (answer_sorted inp) (answer_nodup out) (answer_nodup inp)
    intro s
    simp only [answer_multi_named, hs, hg]
  · apply bool_eq_of_iff (answer_binary_named out)
    simp only [answer_binary_named, hc, hg]

def renameInp (f : String → String) (inp : Inp) : Inp where
  edges := inp.edges.map (fun e => (f e.1, f e.2))
  speakers := inp.speakers.map f
  claimers := inp.claimers.map f

theorem mem_map_bij {α β : Type} (f : α → β) (g : β → α)
    (h1 : ∀ a, g (f a) = a) (h2 : ∀ b, f (g b) = b) (l : List α) (b : β) :
    b ∈ l.map f ↔ g b ∈ l := by
  constructor
  · intro h
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h
    simpa only [h1] using ha
  · intro h
    exact List.mem_map.mpr ⟨g b, h, h2 b⟩

theorem renamed_edges (inp : Inp) (f g : String → String)
    (h1 : ∀ s, g (f s) = s) (h2 : ∀ s, f (g s) = s) (b a : String) :
    (b, a) ∈ (renameInp f inp).edges ↔ (g b, g a) ∈ inp.edges := by
  exact mem_map_bij (fun e => (f e.1, f e.2)) (fun e => (g e.1, g e.2))
    (fun e => by simp [h1]) (fun e => by simp [h2]) inp.edges (b, a)

theorem renamed_nodes (inp : Inp) (f g : String → String)
    (h1 : ∀ s, g (f s) = s) (h2 : ∀ s, f (g s) = s) (s : String) :
    s ∈ nodesOf (renameInp f inp) ↔ g s ∈ nodesOf inp := by
  simp only [mem_nodesOf]
  have hsp := mem_map_bij f g h1 h2 inp.speakers s
  constructor
  · rintro (hs | ⟨e, he, hr⟩)
    · exact Or.inl (hsp.mp hs)
    · refine Or.inr ⟨(g e.1, g e.2), (renamed_edges inp f g h1 h2 _ _).mp he, ?_⟩
      rcases hr with h | h
      · exact Or.inl (congrArg g h)
      · exact Or.inr (congrArg g h)
  · rintro (hs | ⟨e, he, hr⟩)
    · exact Or.inl (hsp.mpr hs)
    · refine Or.inr ⟨(f e.1, f e.2), ?_, ?_⟩
      · exact List.mem_map.mpr ⟨e, he, rfl⟩
      · rcases hr with h | h
        · exact Or.inl ((congrArg f h).trans (h2 s))
        · exact Or.inr ((congrArg f h).trans (h2 s))

/-- Arbitrary bijective renaming preserves membership and the binary answer.
    Sorting is applied again because a bijection need not preserve lexical order. -/
theorem answer_rename (inp : Inp) (f g : String → String)
    (h1 : ∀ s, g (f s) = s) (h2 : ∀ s, f (g s) = s) :
    answer (renameInp f inp) = (sortNames ((answer inp).1.map f), (answer inp).2) := by
  have hg := namedGrounded_iso inp (renameInp f inp) f g h1 h2
    (renamed_nodes inp f g h1 h2) (renamed_edges inp f g h1 h2)
  apply Prod.ext
  · apply sorted_eq_of_members (answer_sorted _) (sortNames_sorted _) (answer_nodup _)
    · apply (List.mergeSort_perm _ _).nodup_iff.mpr
      exact nodup_map_inj f (fun a b h => by have := congrArg g h; simpa only [h1] using this)
        _ (answer_nodup inp)
    · intro s
      rw [answer_multi_named, sortNames, mem_mergeSort, mem_map_bij f g h1 h2]
      rw [answer_multi_named, hg]
      exact and_congr (mem_map_bij f g h1 h2 inp.speakers s) Iff.rfl
  · apply bool_eq_of_iff (answer_binary_named _)
    rw [answer_binary_named]
    constructor
    · rintro ⟨s, hs, hG⟩
      exact ⟨f s, List.mem_map.mpr ⟨s, hs, rfl⟩, by rw [hg, h1]; exact hG⟩
    · rintro ⟨s, hs, hG⟩
      exact ⟨g s, (mem_map_bij f g h1 h2 inp.claimers s).mp hs, by rw [← hg]; exact hG⟩

end PART

/-! ## JSON Lines front end

The transport layer uses Lean's maintained JSON parser. The semantic proofs above
cover `PART.answer`; JSON parsing and IO are tested by the differential harness.
-/
namespace JSON

def parseInput (line : String) : Except String PART.Inp := do
  let j ← Lean.Json.parse line
  let raw ← j.getObjValAs? (List (List String)) "edges"
  let edges ← raw.mapM fun e => match e with
    | [a, b] => pure (a, b)
    | _ => throw "edge must contain exactly two strings"
  let speakers ← j.getObjValAs? (List String) "speakers"
  let claimers ← j.getObjValAs? (List String) "claimers"
  return ⟨edges, speakers, claimers⟩

def dump (a : List String × Bool) : String :=
  (Lean.Json.mkObj [("multi", Lean.toJson a.1), ("binary", Lean.toJson a.2)]).compress

partial def runLines (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if !line.isEmpty then
    if !line.trimAscii.toString.isEmpty then
      let out := match parseInput line with
        | .ok inp => dump (PART.answer inp)
        | .error _ => (Lean.Json.mkObj [("error", Lean.toJson true)]).compress
      stdout.putStrLn out
      stdout.flush
    runLines stdin stdout

end JSON

def main : IO Unit := do
  JSON.runLines (← IO.getStdin) (← IO.getStdout)
