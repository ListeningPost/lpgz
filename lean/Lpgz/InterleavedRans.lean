/-
  Lpgz/InterleavedRans.lean — Formal verification of NeonFW-SLM v2:
    1. 4-Way Stream Split / Join Bijection (exact for all `bs : List Byte`, incl. `len < 4`)
    2. 4-Way Interleaved rANS with super-chunking (`SC_STEPS = 4096`) and shared
       online-SGD fast-weight neural state (`decompressBlock4_compressBlock4`, injectivity)
    3. Multi-Block `LPZF` Frame Completeness (`decompressFrame_compressFrame`, injectivity)
    4. Pluggable Drop-In `NeuralBackboneSpec` & `FastWeightLayerSpec` Universality Theorem
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans
import Lpgz.Completeness

namespace Lpgz

/-- Super-chunk step count matching `SC_STEPS = 4096` in `rust/src/engine.rs`. -/
abbrev SC_STEPS : Nat := 4096

/-- Default LPZF block size matching `BLOCK_SIZE = 65536` in `rust/src/engine.rs`. -/
abbrev BLOCK_SIZE : Nat := 65536

/-! ### 4-Lane Container (`Quad`) -/

/-- A 4-lane tuple corresponding to the 4 interleaved rANS streams. -/
structure Quad (α : Type) where
  s0 : α
  s1 : α
  s2 : α
  s3 : α
  deriving Repr, DecidableEq

namespace Quad

/-- Map a function across all 4 lanes. -/
def map {α β : Type} (f : α → β) (q : Quad α) : Quad β :=
  ⟨f q.s0, f q.s1, f q.s2, f q.s3⟩

/-- Zip two 4-lane tuples with a binary function. -/
def zipWith {α β γ : Type} (f : α → β → γ) (a : Quad α) (b : Quad β) : Quad γ :=
  ⟨f a.s0 b.s0, f a.s1 b.s1, f a.s2 b.s2, f a.s3 b.s3⟩

/-- All 4 rANS states satisfy the `RansState.Valid` invariant. -/
def Valid (q : Quad RansState) : Prop :=
  q.s0.Valid ∧ q.s1.Valid ∧ q.s2.Valid ∧ q.s3.Valid

/-- Initial 4-lane rANS state. -/
def initRans : Quad RansState :=
  ⟨RansState.init, RansState.init, RansState.init, RansState.init⟩

theorem initRans_valid : initRans.Valid :=
  ⟨RansState.init_valid, RansState.init_valid, RansState.init_valid, RansState.init_valid⟩

/-- Decidable check for `Quad.Valid`. -/
def isValidBool (q : Quad RansState) : Bool :=
  (RANS_L ≤ q.s0.x && q.s0.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s1.x && q.s1.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s2.x && q.s2.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s3.x && q.s3.x < RANS_L * RANS_B)

theorem isValidBool_eq_true_iff (q : Quad RansState) :
    q.isValidBool = true ↔ q.Valid := by
  simp [isValidBool, Valid, RansState.Valid, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

end Quad

/-! ### 1. 4-Way Stream Split / Join Bijection -/

/-- Decomposition of a byte block into 4 contiguous equal-length quarter-streams
    plus `rem < 4` tail bytes (matching `compress_block_with_ctx` in `engine.rs`). -/
structure Split4 where
  s0   : List Byte
  s1   : List Byte
  s2   : List Byte
  s3   : List Byte
  tail : List Byte
  deriving Repr, DecidableEq

/-- Split any byte sequence `bs` into 4 quarter-streams of length `L = bs.length / 4`
    and a tail of length `bs.length % 4 < 4`. -/
def split4 (bs : List Byte) : Split4 :=
  let L := bs.length / 4
  { s0   := bs.take L
    s1   := (bs.drop L).take L
    s2   := (bs.drop (2 * L)).take L
    s3   := (bs.drop (3 * L)).take L
    tail := bs.drop (4 * L) }

/-- Rejoin 4 quarter-streams and a tail back into a single byte sequence. -/
def join4 (sp : Split4) : List Byte :=
  sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail

/-- Exact length invariants of `split4` for all `bs : List Byte` (including `bs.length < 4`). -/
theorem split4_lengths (bs : List Byte) :
    let sp := split4 bs
    let L := bs.length / 4
    sp.s0.length = L ∧
    sp.s1.length = L ∧
    sp.s2.length = L ∧
    sp.s3.length = L ∧
    sp.tail.length = bs.length % 4 ∧
    sp.tail.length < 4 := by
  simp only [split4, List.length_take, List.length_drop]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega⟩

/-- **4-Way Split/Join Left Inverse**: `join4 (split4 bs) = bs` for EVERY `bs : List Byte`. -/
theorem join4_split4 (bs : List Byte) : join4 (split4 bs) = bs := by
  unfold join4 split4
  dsimp only
  let L := bs.length / 4
  change bs.take L ++ (bs.drop L).take L ++ (bs.drop (2 * L)).take L ++
      (bs.drop (3 * L)).take L ++ bs.drop (4 * L) = bs
  have h3 : (bs.drop (3 * L)).take L ++ bs.drop (4 * L) = bs.drop (3 * L) := by
    have h4 : bs.drop (4 * L) = (bs.drop (3 * L)).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h4, List.take_append_drop]
  have h2 : (bs.drop (2 * L)).take L ++ bs.drop (3 * L) = bs.drop (2 * L) := by
    have h3' : bs.drop (3 * L) = (bs.drop (2 * L)).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h3', List.take_append_drop]
  have h1 : (bs.drop L).take L ++ bs.drop (2 * L) = bs.drop L := by
    have h2' : bs.drop (2 * L) = (bs.drop L).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h2', List.take_append_drop]
  rw [List.append_assoc, List.append_assoc, List.append_assoc, h3, h2, h1, List.take_append_drop]

private theorem take_append_eq_left {α : Type} (xs ys : List α) {n : Nat} (h : xs.length = n) :
    (xs ++ ys).take n = xs := by
  subst h
  simp

private theorem drop_append_eq_right {α : Type} (xs ys : List α) {n : Nat} (h : xs.length = n) :
    (xs ++ ys).drop n = ys := by
  subst h
  simp

/-- **4-Way Split/Join Right Inverse**: any well-formed `Split4` (4 streams of equal
    length `L` and `tail.length < 4`) is recovered exactly by `split4 (join4 sp)`. -/
theorem split4_join4 (sp : Split4) (L : Nat)
    (h0 : sp.s0.length = L) (h1 : sp.s1.length = L)
    (h2 : sp.s2.length = L) (h3 : sp.s3.length = L)
    (ht : sp.tail.length < 4) :
    split4 (join4 sp) = sp := by
  unfold split4 join4
  have hlen : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).length / 4 = L := by
    simp [h0, h1, h2, h3]
    omega
  rw [hlen]
  have ha0 : sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail =
      sp.s0 ++ (sp.s1 ++ (sp.s2 ++ (sp.s3 ++ sp.tail))) := by
    simp [List.append_assoc]
  have hd1 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop L =
      sp.s1 ++ (sp.s2 ++ (sp.s3 ++ sp.tail)) := by
    rw [ha0]; exact drop_append_eq_right sp.s0 _ h0
  have hd2 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (2 * L) =
      sp.s2 ++ (sp.s3 ++ sp.tail) := by
    have : 2 * L = L + L := by omega
    rw [this, ← List.drop_drop, hd1]
    exact drop_append_eq_right sp.s1 _ h1
  have hd3 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (3 * L) =
      sp.s3 ++ sp.tail := by
    have : 3 * L = 2 * L + L := by omega
    rw [this, ← List.drop_drop, hd2]
    exact drop_append_eq_right sp.s2 _ h2
  have hd4 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (4 * L) =
      sp.tail := by
    have : 4 * L = 3 * L + L := by omega
    rw [this, ← List.drop_drop, hd3]
    exact drop_append_eq_right sp.s3 _ h3
  cases sp with
  | mk s0 s1 s2 s3 tail =>
    dsimp only at h0 h1 h2 h3 ht ha0 hd1 hd2 hd3 hd4 ⊢
    congr 1
    · rw [ha0]; exact take_append_eq_left s0 _ h0
    · rw [hd1]; exact take_append_eq_left s1 _ h1
    · rw [hd2]; exact take_append_eq_left s2 _ h2
    · rw [hd3]; exact take_append_eq_left s3 _ h3

/-! ### Zip / Unzip between 4 Byte Streams and Lockstep `List (Quad Byte)` -/

/-- Zip 4 byte streams step-by-step into lockstep 4-lane steps. -/
def zip4 : List Byte → List Byte → List Byte → List Byte → List (Quad Byte)
  | b0 :: r0, b1 :: r1, b2 :: r2, b3 :: r3 => ⟨b0, b1, b2, b3⟩ :: zip4 r0 r1 r2 r3
  | _, _, _, _ => []

/-- Unzip lockstep 4-lane steps back into 4 byte streams. -/
def unzip4 : List (Quad Byte) → Quad (List Byte)
  | [] => ⟨[], [], [], []⟩
  | q :: qs =>
    let rest := unzip4 qs
    ⟨q.s0 :: rest.s0, q.s1 :: rest.s1, q.s2 :: rest.s2, q.s3 :: rest.s3⟩

theorem unzip4_zip4 (s0 s1 s2 s3 : List Byte) (L : Nat)
    (h0 : s0.length = L) (h1 : s1.length = L) (h2 : s2.length = L) (h3 : s3.length = L) :
    unzip4 (zip4 s0 s1 s2 s3) = ⟨s0, s1, s2, s3⟩ := by
  induction L generalizing s0 s1 s2 s3 with
  | zero =>
    cases s0 with
    | cons => simp at h0
    | nil =>
      cases s1 with
      | cons => simp at h1
      | nil =>
        cases s2 with
        | cons => simp at h2
        | nil =>
          cases s3 with
          | cons => simp at h3
          | nil => rfl
  | succ L ih =>
    cases s0 with
    | nil => simp at h0
    | cons b0 r0 =>
      cases s1 with
      | nil => simp at h1
      | cons b1 r1 =>
        cases s2 with
        | nil => simp at h2
        | cons b2 r2 =>
          cases s3 with
          | nil => simp at h3
          | cons b3 r3 =>
            simp only [zip4, unzip4]
            rw [ih r0 r1 r2 r3 (by simpa using h0) (by simpa using h1)
                  (by simpa using h2) (by simpa using h3)]

theorem zip4_unzip4 (qs : List (Quad Byte)) :
    let u := unzip4 qs
    zip4 u.s0 u.s1 u.s2 u.s3 = qs := by
  induction qs with
  | nil => rfl
  | cons q qs ih =>
    simp only [unzip4, zip4]
    rw [ih]

/-! ### Generic Fixed-Size Chunking (Used for Both Super-Chunks and LPZF Blocks) -/

/-- Partition any list `xs` into contiguous chunks of size at most `k` (`k > 0`).
    Returns `[]` for `xs = []`. -/
def chunkList {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) : List (List α) :=
  match xs with
  | [] => []
  | x :: rest => (x :: rest).take k :: chunkList k hk ((x :: rest).drop k)
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-- Concatenating (`flatten`) all chunks recovers `xs` identically. -/
theorem chunkList_flatten {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) :
    (chunkList k hk xs).flatten = xs := by
  match xs with
  | [] =>
    unfold chunkList
    rfl
  | x :: rest =>
    unfold chunkList
    rw [List.flatten_cons, chunkList_flatten k hk ((x :: rest).drop k), List.take_append_drop]
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-- Every chunk produced by `chunkList k hk xs` has length `≤ k`. -/
theorem chunkList_length_le {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) :
    ∀ c ∈ chunkList k hk xs, c.length ≤ k := by
  match xs with
  | [] =>
    unfold chunkList
    intro c hc; simp at hc
  | x :: rest =>
    unfold chunkList
    intro c hc
    simp only [List.mem_cons] at hc
    rcases hc with rfl | hmem
    · simp only [List.length_take]; exact Nat.min_le_left _ _
    · exact chunkList_length_le k hk ((x :: rest).drop k) c hmem
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-! ### 2. 4-Way Interleaved rANS with Shared Causal Fast-Weight Neural Model -/

/-- General interface for a 4-way lockstep causal nibble predictor with shared
    online-SGD fast-weight state (matching NeonFW-SLM v2 in `rust/src/engine.rs`). -/
structure Causal4Model where
  State     : Type
  initState : State
  predictHi : State → Quad PositivePMF
  predictLo : State → Quad Nibble → Quad PositivePMF
  update    : State → Quad Byte → State

/-- Run the 4-way causal model forward over a super-chunk of lockstep `Quad Byte` steps,
    producing 4 per-lane `(Nibble × PositivePMF)` streams and the final shared state. -/
def causal4Symbols (M : Causal4Model) (st : M.State) :
    List (Quad Byte) → Quad (List (Nibble × PositivePMF)) × M.State
  | [] => (⟨[], [], [], []⟩, st)
  | q :: qs =>
    let hi := q.map hiNibble
    let lo := q.map loNibble
    let pmfHi := M.predictHi st
    let pmfLo := M.predictLo st hi
    let (rest, stFinal) := causal4Symbols M (M.update st q) qs
    (⟨(hi.s0, pmfHi.s0) :: (lo.s0, pmfLo.s0) :: rest.s0,
      (hi.s1, pmfHi.s1) :: (lo.s1, pmfLo.s1) :: rest.s1,
      (hi.s2, pmfHi.s2) :: (lo.s2, pmfLo.s2) :: rest.s2,
      (hi.s3, pmfHi.s3) :: (lo.s3, pmfLo.s3) :: rest.s3⟩,
     stFinal)

/-- Every PMF emitted across all 4 lanes by `causal4Symbols` is strictly positive
    and satisfies Kraft's equality (`cum 16 = TFREQ`). -/
theorem causal4Symbols_kraft_complete (M : Causal4Model) (st : M.State) (qs : List (Quad Byte)) :
    let syms := (causal4Symbols M st qs).1
    (∀ p ∈ syms.s0, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s1, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s2, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s3, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) := by
  refine ⟨fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩⟩

/-- Encode 4 independent symbol streams into 4 independent rANS states. -/
def encodeQuadStream (syms : Quad (List (Nibble × PositivePMF))) (base : Quad RansState) :
    Quad RansState :=
  ⟨encodeStream syms.s0 base.s0,
   encodeStream syms.s1 base.s1,
   encodeStream syms.s2 base.s2,
   encodeStream syms.s3 base.s3⟩

theorem encodeQuadStream_valid (syms : Quad (List (Nibble × PositivePMF)))
    (base : Quad RansState) (hv : base.Valid) :
    (encodeQuadStream syms base).Valid :=
  ⟨encodeStream_valid syms.s0 base.s0 hv.1,
   encodeStream_valid syms.s1 base.s1 hv.2.1,
   encodeStream_valid syms.s2 base.s2 hv.2.2.1,
   encodeStream_valid syms.s3 base.s3 hv.2.2.2⟩

/-- Decode one nibble from each of the 4 rANS streams in lockstep. -/
def decodeQuadSymbol (pmfs : Quad PositivePMF) (st : Quad RansState) :
    Quad Nibble × Quad RansState :=
  let (n0, r0) := decodeSymbol pmfs.s0 st.s0
  let (n1, r1) := decodeSymbol pmfs.s1 st.s1
  let (n2, r2) := decodeSymbol pmfs.s2 st.s2
  let (n3, r3) := decodeSymbol pmfs.s3 st.s3
  (⟨n0, n1, n2, n3⟩, ⟨r0, r1, r2, r3⟩)

/-- 4-way lockstep causal decompression loop for a single super-chunk. -/
def decompressSuperChunk4Loop (M : Causal4Model) :
    Nat → M.State → Quad RansState → List (Quad Byte) × M.State × Quad RansState
  | 0, mState, rState => ([], mState, rState)
  | n + 1, mState, rState =>
    let pmfHi := M.predictHi mState
    let (hi, rState1) := decodeQuadSymbol pmfHi rState
    let pmfLo := M.predictLo mState hi
    let (lo, rState2) := decodeQuadSymbol pmfLo rState1
    let q : Quad Byte := Quad.zipWith byteOfNibbles hi lo
    let mState' := M.update mState q
    let (rest, mFinal, rFinal) := decompressSuperChunk4Loop M n mState' rState2
    (q :: rest, mFinal, rFinal)

/-- **4-Way Causal Lockstep Invariance Theorem**:
    Decoding `qs.length` lockstep 4-way steps from `encodeQuadStream (causal4Symbols M mState qs).1 rBase`
    recovers the exact `Quad Byte` sequence `qs`, ends in the exact same shared neural
    state `(causal4Symbols M mState qs).2`, and restores all 4 rANS states to `rBase`. -/
theorem causal4_lockstep_invariance (M : Causal4Model) (qs : List (Quad Byte))
    (mState : M.State) (rBase : Quad RansState) (hr : rBase.Valid) :
    decompressSuperChunk4Loop M qs.length mState
      (encodeQuadStream (causal4Symbols M mState qs).1 rBase) =
      (qs, (causal4Symbols M mState qs).2, rBase) := by
  induction qs generalizing mState with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.length_cons, causal4Symbols, encodeQuadStream, decompressSuperChunk4Loop,
      decodeQuadSymbol, encodeStream, Quad.zipWith]
    have hv0_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s0 rBase.s0 hr.1
    have hv1_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s1 rBase.s1 hr.2.1
    have hv2_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s2 rBase.s2 hr.2.2.1
    have hv3_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s3 rBase.s3 hr.2.2.2
    have hv0_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s0 (q.map loNibble).s0 _ hv0_t
    have hv1_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s1 (q.map loNibble).s1 _ hv1_t
    have hv2_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s2 (q.map loNibble).s2 _ hv2_t
    have hv3_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s3 (q.map loNibble).s3 _ hv3_t
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s0 (q.map hiNibble).s0 _ hv0_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s1 (q.map hiNibble).s1 _ hv1_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s2 (q.map hiNibble).s2 _ hv2_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s3 (q.map hiNibble).s3 _ hv3_lo]
    dsimp only
    have hhi_eq : (⟨(q.map hiNibble).s0, (q.map hiNibble).s1,
                    (q.map hiNibble).s2, (q.map hiNibble).s3⟩ : Quad Nibble) = q.map hiNibble := rfl
    rw [hhi_eq]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s0 (q.map loNibble).s0 _ hv0_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s1 (q.map loNibble).s1 _ hv1_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s2 (q.map loNibble).s2 _ hv2_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s3 (q.map loNibble).s3 _ hv3_t]
    dsimp only
    have hq_eq : (⟨byteOfNibbles (q.map hiNibble).s0 (q.map loNibble).s0,
                   byteOfNibbles (q.map hiNibble).s1 (q.map loNibble).s1,
                   byteOfNibbles (q.map hiNibble).s2 (q.map loNibble).s2,
                   byteOfNibbles (q.map hiNibble).s3 (q.map loNibble).s3⟩ : Quad Byte) = q := by
      cases q; simp [Quad.map, byteOfNibbles_nibbles]
    rw [hq_eq]
    have hih := ih (M.update mState q)
    simp only [encodeQuadStream] at hih
    rw [hih]

/-- Compressed representation of a single super-chunk (up to `SC_STEPS = 4096` lockstep steps). -/
structure SuperChunk4 where
  steps  : Nat
  states : Quad RansState
  deriving Repr, DecidableEq

/-- Encode a list of super-chunks, threading the shared causal neural state across
    super-chunks while resetting the 4 rANS states to `Quad.initRans` per super-chunk. -/
def encodeSuperChunks4 (M : Causal4Model) (mState : M.State) :
    List (List (Quad Byte)) → List SuperChunk4
  | [] => []
  | sc :: rest =>
    let (syms, mNext) := causal4Symbols M mState sc
    let encoded : SuperChunk4 := ⟨sc.length, encodeQuadStream syms Quad.initRans⟩
    encoded :: encodeSuperChunks4 M mNext rest

/-- Decode a list of super-chunks, verifying all 4 rANS state invariants before each
    super-chunk and verifying clean return to `Quad.initRans` after each super-chunk. -/
def decodeSuperChunks4 (M : Causal4Model) (mState : M.State) :
    List SuperChunk4 → Option (List (Quad Byte))
  | [] => some []
  | sc :: rest =>
    if sc.states.isValidBool then
      let (qs, mNext, rFinal) := decompressSuperChunk4Loop M sc.steps mState sc.states
      if rFinal == Quad.initRans then
        match decodeSuperChunks4 M mNext rest with
        | some qsRest => some (qs ++ qsRest)
        | none => none
      else
        none
    else
      none

theorem encodeSuperChunks4_valid (M : Causal4Model) (mState : M.State)
    (scs : List (List (Quad Byte))) :
    ∀ sc ∈ encodeSuperChunks4 M mState scs, sc.states.Valid := by
  induction scs generalizing mState with
  | nil => intro sc h; simp [encodeSuperChunks4] at h
  | cons sc rest ih =>
    intro c hc
    simp only [encodeSuperChunks4, List.mem_cons] at hc
    rcases hc with rfl | hmem
    · exact encodeQuadStream_valid _ Quad.initRans Quad.initRans_valid
    · exact ih (causal4Symbols M mState sc).2 c hmem

theorem decodeSuperChunks4_encodeSuperChunks4 (M : Causal4Model) (mState : M.State)
    (scs : List (List (Quad Byte))) :
    decodeSuperChunks4 M mState (encodeSuperChunks4 M mState scs) = some scs.flatten := by
  induction scs generalizing mState with
  | nil => rfl
  | cons sc rest ih =>
    simp only [encodeSuperChunks4, decodeSuperChunks4, List.flatten_cons]
    have hv : (encodeQuadStream (causal4Symbols M mState sc).1 Quad.initRans).Valid :=
      encodeQuadStream_valid _ Quad.initRans Quad.initRans_valid
    have hvb : (encodeQuadStream (causal4Symbols M mState sc).1 Quad.initRans).isValidBool = true :=
      (Quad.isValidBool_eq_true_iff _).mpr hv
    simp only [hvb, ↓reduceIte]
    rw [causal4_lockstep_invariance M sc mState Quad.initRans Quad.initRans_valid]
    simp only [beq_self_eq_true, ↓reduceIte]
    rw [ih (causal4Symbols M mState sc).2]

/-- Compressed representation of a 4-way interleaved rANS block:
    `tail` (`rem < 4` raw tail bytes) + super-chunks of 4 independent rANS bitstreams. -/
structure CompressedBlock4 where
  tail   : List Byte
  chunks : List SuperChunk4
  deriving Repr, DecidableEq

/-- Compress any finite byte block `bs : List Byte` with 4-way interleaved rANS
    and super-chunks of `SC_STEPS = 4096` steps. -/
def compressBlock4 (M : Causal4Model) (bs : List Byte) : CompressedBlock4 :=
  let sp := split4 bs
  let steps := zip4 sp.s0 sp.s1 sp.s2 sp.s3
  let scs := chunkList SC_STEPS (by decide) steps
  { tail   := sp.tail
    chunks := encodeSuperChunks4 M M.initState scs }

/-- Decompress a 4-way interleaved rANS block `cb : CompressedBlock4`. -/
def decompressBlock4 (M : Causal4Model) (cb : CompressedBlock4) : Option (List Byte) :=
  if cb.tail.length < 4 then
    match decodeSuperChunks4 M M.initState cb.chunks with
    | none => none
    | some qs =>
      let u := unzip4 qs
      some (join4 ⟨u.s0, u.s1, u.s2, u.s3, cb.tail⟩)
  else
    none

theorem compressBlock4_valid (M : Causal4Model) (bs : List Byte) :
    (compressBlock4 M bs).tail.length < 4 ∧
    ∀ sc ∈ (compressBlock4 M bs).chunks, sc.states.Valid := by
  unfold compressBlock4
  have hlen := split4_lengths bs
  exact ⟨hlen.2.2.2.2.2, encodeSuperChunks4_valid M M.initState _⟩

/-- **4-Way Interleaved rANS Completeness Theorem**:
    For EVERY 4-way causal neural model `M` and EVERY finite byte sequence `bs : List Byte`
    (including `bs = []` and `bs.length < 4`), `decompressBlock4 M (compressBlock4 M bs) = some bs`. -/
theorem decompressBlock4_compressBlock4 (M : Causal4Model) (bs : List Byte) :
    decompressBlock4 M (compressBlock4 M bs) = some bs := by
  unfold decompressBlock4 compressBlock4
  dsimp only
  have hlen := split4_lengths bs
  have ht : (split4 bs).tail.length < 4 := hlen.2.2.2.2.2
  simp only [ht, ↓reduceIte]
  rw [decodeSuperChunks4_encodeSuperChunks4]
  rw [chunkList_flatten]
  dsimp only
  rw [unzip4_zip4 (split4 bs).s0 (split4 bs).s1 (split4 bs).s2 (split4 bs).s3 (bs.length / 4)
        hlen.1 hlen.2.1 hlen.2.2.1 hlen.2.2.2.1]
  dsimp only
  rw [join4_split4 bs]

/-- **4-Way Interleaved rANS Injectivity**:
    Distinct byte sequences always produce distinct 4-way compressed blocks. -/
theorem compressBlock4_injective (M : Causal4Model) (a b : List Byte)
    (h : compressBlock4 M a = compressBlock4 M b) : a = b := by
  have ha := decompressBlock4_compressBlock4 M a
  have hb := decompressBlock4_compressBlock4 M b
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-! ### 3. Multi-Block `LPZF` Frame Completeness -/

/-- Formal model of a multi-block `LPZF` frame: original byte length, fixed block size,
    and the block table of independently compressed 4-way blocks. -/
structure CompressedFrame where
  origSize  : Nat
  blockSize : Nat
  blocks    : List CompressedBlock4
  deriving Repr, DecidableEq

/-- Compress any arbitrary byte sequence `bs : List Byte` into a multi-block `LPZF` frame
    with block size `B > 0`, compressing each block independently with `compressBlock4 M`. -/
def compressFrame (M : Causal4Model) (B : Nat) (hB : 0 < B) (bs : List Byte) : CompressedFrame :=
  { origSize  := bs.length
    blockSize := B
    blocks    := (chunkList B hB bs).map (compressBlock4 M) }

/-- Decompress a list of independent compressed blocks. -/
def decompressBlockList (M : Causal4Model) : List CompressedBlock4 → Option (List (List Byte))
  | [] => some []
  | cb :: rest =>
    match decompressBlock4 M cb, decompressBlockList M rest with
    | some bs, some restBs => some (bs :: restBs)
    | _, _ => none

/-- Decompress a multi-block `LPZF` frame, verifying `blockSize > 0`, block-level
    decompression of every block, and exact original length match. -/
def decompressFrame (M : Causal4Model) (fr : CompressedFrame) : Option (List Byte) :=
  if 0 < fr.blockSize then
    match decompressBlockList M fr.blocks with
    | none => none
    | some bss =>
      let out := bss.flatten
      if out.length == fr.origSize then some out else none
  else
    none

private theorem decompressBlockList_map_compressBlock4 (M : Causal4Model)
    (bss : List (List Byte)) :
    decompressBlockList M (bss.map (compressBlock4 M)) = some bss := by
  induction bss with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.map_cons, decompressBlockList, decompressBlock4_compressBlock4, ih]

/-- **Multi-Block LPZF Frame Completeness Theorem**:
    For EVERY 4-way causal model `M`, EVERY block size `B > 0`, and EVERY byte sequence
    `bs : List Byte`, `decompressFrame M (compressFrame M B hB bs) = some bs`. -/
theorem decompressFrame_compressFrame (M : Causal4Model) (B : Nat) (hB : 0 < B)
    (bs : List Byte) :
    decompressFrame M (compressFrame M B hB bs) = some bs := by
  unfold decompressFrame compressFrame
  dsimp only
  simp only [hB, ↓reduceIte]
  rw [decompressBlockList_map_compressBlock4]
  dsimp only
  rw [chunkList_flatten]
  simp

/-- **Multi-Block LPZF Frame Injectivity**:
    Distinct byte sequences always produce distinct LPZF frames. -/
theorem compressFrame_injective (M : Causal4Model) (B : Nat) (hB : 0 < B)
    (a b : List Byte) (h : compressFrame M B hB a = compressFrame M B hB b) : a = b := by
  have ha := decompressFrame_compressFrame M B hB a
  have hb := decompressFrame_compressFrame M B hB b
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-- Default `LPZF` frame compressor instantiated at `BLOCK_SIZE = 65536`. -/
def compressLPZF (M : Causal4Model) (bs : List Byte) : CompressedFrame :=
  compressFrame M BLOCK_SIZE (by decide) bs

/-- Default `LPZF` frame decompressor. -/
def decompressLPZF (M : Causal4Model) (fr : CompressedFrame) : Option (List Byte) :=
  decompressFrame M fr

theorem decompressLPZF_compressLPZF (M : Causal4Model) (bs : List Byte) :
    decompressLPZF M (compressLPZF M bs) = some bs :=
  decompressFrame_compressFrame M BLOCK_SIZE (by decide) bs

/-! ### 4. Pluggable Drop-In `NeuralBackboneSpec` & Universality Theorem -/

/-- Pluggable neural backbone interface for NeonFW-SLM v2.
    Any pretrained causal neural backbone (e.g. NSLM0001, quantized INT8/INT4
    transformers, CNNs, or future larger backbones) implementing this interface
    can be dropped into the codec without changing the entropy coder or frame format. -/
structure NeuralBackboneSpec where
  BackboneState : Type
  initBackbone  : BackboneState
  logitsHi      : BackboneState → Quad (Nibble → Int)
  logitsLo      : BackboneState → Quad Nibble → Quad (Nibble → Int)
  stepBackbone  : BackboneState → Quad Byte → BackboneState

/-- Shared online-SGD fast-weight neural layer interface (modeling the L2-resident
    INT8 Q3.4 O1/O2/O4/O7/S3 fast-weight tables + learned neural gate in `engine.rs`). -/
structure FastWeightLayerSpec where
  FWState    : Type
  initFW     : FWState
  fwLogitsHi : FWState → Quad (Nibble → Int)
  fwLogitsLo : FWState → Quad Nibble → Quad (Nibble → Int)
  gateHi     : FWState → Int × Int
  gateLo     : FWState → Quad Nibble → Int × Int
  sgdStep    : FWState → Quad Byte → FWState

/-- Combine ANY pluggable `NeuralBackboneSpec` with ANY `FastWeightLayerSpec`
    into a `Causal4Model` via gated logit mixing and exact `softmaxQuantize`. -/
def neonFWSLMv2 (bb : NeuralBackboneSpec) (fw : FastWeightLayerSpec) : Causal4Model where
  State := bb.BackboneState × fw.FWState
  initState := (bb.initBackbone, fw.initFW)
  predictHi := fun (bst, fst) =>
    let (α, β) := fw.gateHi fst
    let bLog := bb.logitsHi bst
    let fLog := fw.fwLogitsHi fst
    Quad.zipWith (fun bl fl => softmaxQuantize fun s => α * bl s + β * fl s) bLog fLog
  predictLo := fun (bst, fst) hi =>
    let (α, β) := fw.gateLo fst hi
    let bLog := bb.logitsLo bst hi
    let fLog := fw.fwLogitsLo fst hi
    Quad.zipWith (fun bl fl => softmaxQuantize fun s => α * bl s + β * fl s) bLog fLog
  update := fun (bst, fst) q =>
    (bb.stepBackbone bst q, fw.sgdStep fst q)

/-- Packaging predicate: a `Causal4Model` yields a complete, injective, state-valid,
    Kraft-valid lossless compression algorithm at both 4-way block and LPZF frame levels. -/
def IsCompleteCodecV2 (M : Causal4Model) (B : Nat) (hB : 0 < B) : Prop :=
  (∀ bs : List Byte, decompressBlock4 M (compressBlock4 M bs) = some bs) ∧
  (∀ a b : List Byte, compressBlock4 M a = compressBlock4 M b → a = b) ∧
  (∀ bs : List Byte, (compressBlock4 M bs).tail.length < 4 ∧
    ∀ sc ∈ (compressBlock4 M bs).chunks, sc.states.Valid) ∧
  (∀ bs : List Byte, decompressFrame M (compressFrame M B hB bs) = some bs) ∧
  (∀ a b : List Byte, compressFrame M B hB a = compressFrame M B hB b → a = b) ∧
  (∀ st qs,
    let syms := (causal4Symbols M st qs).1
    (∀ p ∈ syms.s0, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s1, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s2, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s3, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ))

/-- **NeonFW-SLM v2 Universal Completeness Theorem**:
    For ANY pluggable neural backbone `bb : NeuralBackboneSpec`, ANY fast-weight layer
    `fw : FastWeightLayerSpec`, and ANY block size `B > 0`, `neonFWSLMv2 bb fw` is a
    complete, injective, state-valid, Kraft-valid lossless compression algorithm. -/
theorem neonfw_slm_v2_universal (bb : NeuralBackboneSpec) (fw : FastWeightLayerSpec)
    (B : Nat) (hB : 0 < B) :
    IsCompleteCodecV2 (neonFWSLMv2 bb fw) B hB :=
  ⟨decompressBlock4_compressBlock4 (neonFWSLMv2 bb fw),
   compressBlock4_injective (neonFWSLMv2 bb fw),
   compressBlock4_valid (neonFWSLMv2 bb fw),
   decompressFrame_compressFrame (neonFWSLMv2 bb fw) B hB,
   compressFrame_injective (neonFWSLMv2 bb fw) B hB,
   causal4Symbols_kraft_complete (neonFWSLMv2 bb fw)⟩

/-- **Drop-In Model Universality Theorem**:
    Replacing any neural backbone `B₁ : NeuralBackboneSpec` with any other backbone
    `B₂ : NeuralBackboneSpec` (including future larger or differently quantized models)
    under any shared fast-weight layer `FW : FastWeightLayerSpec` and any block size
    `B > 0` preserves complete, injective, state-valid, Kraft-valid lossless compression. -/
theorem dropin_backbone_universality
    (B₁ B₂ : NeuralBackboneSpec) (FW : FastWeightLayerSpec)
    (B : Nat) (hB : 0 < B) :
    IsCompleteCodecV2 (neonFWSLMv2 B₁ FW) B hB ∧
    IsCompleteCodecV2 (neonFWSLMv2 B₂ FW) B hB :=
  ⟨neonfw_slm_v2_universal B₁ FW B hB,
   neonfw_slm_v2_universal B₂ FW B hB⟩

end Lpgz
