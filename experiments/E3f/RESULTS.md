# Combined weight λ = 0.5 — results on the 30 earlier sets (17 Nov 2026; descriptive, not independent)

Weight 1/(1 + S+ + λ S−), width 0.4 × median. Same data, seeds and models as E3c (15 natural sets) and E3d (10 synthetic, 5 pilot); reruns reproduced earlier numbers exactly.

| Sets | λ = 1 (plain) | λ = 0.5 (combined) | λ = 0 (class-aware) | balanced |
|---|---|---|---|---|
| 15 natural | +0.04 (worst −0.13) | +0.06 (−0.15) | +0.09 (−0.16) | −0.35 (−0.81) |
| 10 synthetic | +0.05 (−0.11) | +0.08 (−0.20) | +0.11 (−0.17) | +0.01 (−0.05) |
| 5 pilot | +0.14 (−0.14) | +0.13 (−0.14) | +0.11 (−0.13) | +0.30 (−0.15) |
| all 30 | +0.06 (−0.14) | +0.08 (−0.20) | +0.10 (−0.17) | −0.12 (−0.81) |

- Mean between the endpoints, as expected; takes a fair share of each end's strength (public coverage −0.07 → +0.53 → +0.94; Hungary +0.23 → +0.18 → +0.05).
- Worst case −0.20 (synthetic 2-D, class 1 at 20%; CI about ±0.2) is below both endpoints: the expectation "worst case closer to λ = 1" did not hold.
- First independent test of λ = 0.5: CIFAR-10.1/10.2 (E3e, primary score).
