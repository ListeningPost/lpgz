/-
  Lpgz.lean — Root module for the formal completeness proof of the
  LPGZ / NeonFW-SLM neural compression algorithm.
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans
import Lpgz.Completeness

-- Axiom audit: verify zero `sorryAx` and zero custom axioms
#print axioms Lpgz.softmaxQuantize
#print axioms Lpgz.PositivePMF.findSymbol_unique
#print axioms Lpgz.decodeSymbol_encodeSymbol
#print axioms Lpgz.decodeStream_encodeStream
#print axioms Lpgz.causal_lockstep_invariance
#print axioms Lpgz.decompress_compress
#print axioms Lpgz.compress_injective
#print axioms Lpgz.lpgz_complete_compression
#print axioms Lpgz.neonfw_slm_complete_compression
