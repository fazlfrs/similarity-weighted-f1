# Combined weight (boundary dial λ) — protocol (fixed 17 Nov 2026, before running)

**Decision by the user (2026-11-17):** the proposed metric combines variety and closeness to the other class:
w_i = 1 / (1 + S+_i + λ S−_i) = 1 / Σ_j k_ij ([y_i = y_j] + λ [y_i ≠ y_j]); S+ = similarity to same-class items (others), S− = to other-class items. λ = 1: plain SW-F1; λ = 0: class-aware SW. Two dials: width σ and λ. **Default fixed in advance: λ = 0.5, σ = 0.4 × median.** (E0 tests added: λ=1 = plain, λ=0 = class-aware, λ=0.5 between; 18/18 pass.)
**E3f (descriptive, not independent):** recompute on the 30 shifted sets of E3c (15 natural) and E3d (10 synthetic + 5 pilot), where the two endpoints were already seen; report mean and worst gain for λ = 1, 0.5, 0. Expectation (no test): λ = 0.5 lies between the endpoints on mean, with a worst case closer to λ = 1.
**CIFAR E3e amendment (made before the notebook was run):** primary score = combined λ = 0.5 with DINOv2 / σ = 0.4; plain SW and class-aware SW reported as the endpoints. P1 becomes: pooled gain of the combined score > 0 (CI). This is the first independent test of λ = 0.5.

