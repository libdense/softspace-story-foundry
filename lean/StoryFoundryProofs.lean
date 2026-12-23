/-
  StoryFoundryProofs.lean — Pure-Kernel Lean 4.37.1 Formal Spine for `softspace-story-foundry`
  (Waves S1–S5: Sheaf-IPR Narrative Continuity, Hutter 2x MDL Style Gate, SC-049 Character-Voice
   Orthogonality, and Involutory N5 Draft/Cartridge Rewind).

  Zero Mathlib, zero sorry, zero custom axioms, zero native_decide.
  Compile strictly with: `lean -DwarningAsError=true lean/StoryFoundryProofs.lean`
-/

namespace StoryFoundry

/-- Discrete canon entity state: 0 = alive/present, 1 = injured, 2 = deceased, 3 = secret/locked. -/
def isCanonConflict (stateBefore stateAfter : Nat) : Bool :=
  -- Once deceased (2), reappearing alive (0) or injured (1) is an irreducible H^1 canon cocycle
  decide (stateBefore = 2 ∧ (stateAfter = 0 ∨ stateAfter = 1))

/-- Sheaf cocycle count over a list of (before, after) scene-edge entity transitions. -/
def sheafCocycleCount : List (Nat × Nat) -> Nat
  | [] => 0
  | (a, b) :: rest => (if isCanonConflict a b then 1 else 0) + sheafCocycleCount rest

/--
  Theorem 1 (`s1_sheaf_canon_contradiction_detected`):
  Any scene edge where a deceased character (`state = 2`) reappears alive (`state = 0`)
  or injured (`state = 1`) forces `sheafCocycleCount >= 1` (`H^1 != 0`), and `H^1 == 0`
  guarantees zero deceased-character resurrections across the entire edge list.
-/
theorem s1_sheaf_canon_contradiction_detected
    (pre post : List (Nat × Nat)) (after : Nat) (hbad : after = 0 ∨ after = 1) :
    sheafCocycleCount (pre ++ (2, after) :: post) >= 1 := by
  have hsplit : ∀ (xs ys : List (Nat × Nat)),
      sheafCocycleCount (xs ++ ys) = sheafCocycleCount xs + sheafCocycleCount ys := by
    intro xs ys
    induction xs with
    | nil => simp [sheafCocycleCount]
    | cons h t ih =>
      rcases h with ⟨a, b⟩
      simp [sheafCocycleCount, ih]
      omega
  rw [hsplit pre ((2, after) :: post)]
  have hconf : isCanonConflict 2 after = true := by
    unfold isCanonConflict
    simp [hbad]
  simp [sheafCocycleCount, hconf]
  omega

/-- Hutter 2x MDL admission gate for style/character adapter expansion. -/
def styleMdlAccept (bitsSaved deltaBits : Nat) : Bool :=
  decide (bitsSaved > 2 * deltaBits)

/--
  Theorem 2 (`s2_hutter_mdl_style_gate_sound`):
  (a) Uncoupled dummy adapter expansions (`bitsSaved = 0`, `deltaBits > 0`) are strictly rejected.
  (b) Every accepted expansion strictly improves total description length (`bitsSaved > deltaBits`).
-/
theorem s2_hutter_mdl_style_gate_sound (bitsSaved deltaBits : Nat) (hpos : deltaBits > 0) :
    styleMdlAccept 0 deltaBits = false ∧
    (styleMdlAccept bitsSaved deltaBits = true -> bitsSaved > deltaBits) := by
  refine ⟨?_, ?_⟩
  · unfold styleMdlAccept
    simp
  · intro hacc
    unfold styleMdlAccept at hacc
    have hgt : bitsSaved > 2 * deltaBits := of_decide_eq_true hacc
    omega

/-- Exact integer inner product for character-voice subspace orthogonality. -/
def voiceDot : List Int -> List Int -> Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + voiceDot as bs

/-- Division-free SC-049 Gram-Schmidt projection orthogonal to anchor character voice `u`. -/
def voiceProjectNull (u g : List Int) : List Int :=
  let uu := voiceDot u u
  let ug := voiceDot u g
  List.zipWith (fun ui gi => uu * gi - ug * ui) u g

private theorem voiceDot_linear (u g : List Int) (c1 c2 : Int) :
    u.length = g.length ->
    voiceDot u (List.zipWith (fun ui gi => c1 * gi - c2 * ui) u g) =
      c1 * voiceDot u g - c2 * voiceDot u u := by
  intro hlen
  induction u generalizing g with
  | nil =>
    cases g with
    | nil => simp [voiceDot]
    | cons _ _ => simp at hlen
  | cons u0 us ih =>
    cases g with
    | nil => simp at hlen
    | cons g0 gs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      simp only [List.zipWith_cons_cons, voiceDot]
      rw [ih gs hlen]
      have hm : u0 * (c1 * g0 - c2 * u0) = c1 * (u0 * g0) - c2 * (u0 * u0) := by
        rw [Int.mul_sub]
        have h1 : u0 * (c1 * g0) = c1 * (u0 * g0) := by
          rw [← Int.mul_assoc, Int.mul_comm u0 c1, Int.mul_assoc]
        have h2 : u0 * (c2 * u0) = c2 * (u0 * u0) := by
          rw [← Int.mul_assoc, Int.mul_comm u0 c2, Int.mul_assoc]
        rw [h1, h2]
      rw [hm, Int.mul_add, Int.mul_add]
      omega

/--
  Theorem 3 (`s3_sc049_character_voice_orthogonality`):
  Training a new character or scene-mode N2 specialist projected via SC-049 has
  exact zero inner product with any prior mounted character/author voice basis `u`.
-/
theorem s3_sc049_character_voice_orthogonality (u g : List Int) (hlen : u.length = g.length) :
    voiceDot u (voiceProjectNull u g) = 0 := by
  unfold voiceProjectNull
  rw [voiceDot_linear u g (voiceDot u u) (voiceDot u g) hlen]
  rw [Int.mul_comm (voiceDot u g) (voiceDot u u)]
  omega

/--
  Theorem 4 (`s4_n5_draft_and_cartridge_rewind_exact`):
  Involutory N5 XOR rollback over both manuscript draft words and `.mlora.hwm1`
  cartridge words restores the exact prior state bit-for-bit (`memcmp == 0`).
-/
theorem s4_n5_draft_and_cartridge_rewind_exact
    (draftState draftDelta cartState cartDelta : List UInt64)
    (hd : draftState.length = draftDelta.length)
    (hc : cartState.length = cartDelta.length) :
    let xorZip := fun (a b : List UInt64) => List.zipWith (fun x y => x ^^^ y) a b
    xorZip (xorZip draftState draftDelta) draftDelta = draftState ∧
    xorZip (xorZip cartState cartDelta) cartDelta = cartState := by
  have hinv : ∀ (a b : List UInt64), a.length = b.length ->
      List.zipWith (fun x y => x ^^^ y) (List.zipWith (fun x y => x ^^^ y) a b) b = a := by
    intro a b hl
    induction a generalizing b with
    | nil =>
      cases b with
      | nil => rfl
      | cons _ _ => simp at hl
    | cons x xs ih =>
      cases b with
      | nil => simp at hl
      | cons y ys =>
        simp only [List.length_cons, Nat.succ.injEq] at hl
        simp only [List.zipWith_cons_cons]
        have hx : (x ^^^ y) ^^^ y = x := by
          apply UInt64.eq_of_toBitVec_eq
          simp [BitVec.xor_assoc]
        rw [hx, ih ys hl]
  exact ⟨hinv draftState draftDelta hd, hinv cartState cartDelta hc⟩

#print axioms s1_sheaf_canon_contradiction_detected
#print axioms s2_hutter_mdl_style_gate_sound
#print axioms s3_sc049_character_voice_orthogonality
#print axioms s4_n5_draft_and_cartridge_rewind_exact

end StoryFoundry
