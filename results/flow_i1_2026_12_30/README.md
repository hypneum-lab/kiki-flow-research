# I1 · Inertial initialization of the certified inner solve

**30 December 2026 · exploratory engineering pilot · stop this variant.** The current solver already warm-starts each species with the last log scaling vector. In all eight primary pairs, a centered two-point prediction increased the number of scaling iterations. All ten baseline trajectories and all ten autonomous inertial trajectories passed the three-step check. The [historical M5 decision](../../docs/results/2026-10-30-m5-certify-verdict.md) remains failed at 50/60. These short cases were selected using the historical record.

[Runner](../../experiments/flow_i1.py) · [Source hashes](base.sha256) · [Output hashes](runs/SHA256SUMS) · [Decision and cross-check](audit.txt)

## What changes

Within one step and species, let d be the difference of the two previous log scaling vectors. On the third and subsequent consecutive unanchored maps (L = 0), replace only the starting guess with last + 0.5 × (d − mean(d)). A positive anchor resets the streak. A new step clears the history. The current reference, proximal map, objective, search, iteration ceilings and convergence tolerances stay unchanged. A non-finite guess reverts to the previous vector. Any such fallback disqualifies advancement. No extra iteration budget is granted.

B is the instrumented baseline. R solves each step from the exact input of B. Internal linearizations may then differ. I advances autonomously on its own outputs. S replays each baseline call with the same operator and arguments except the initial guess, using the history of B. Only the baseline result is propagated in S. Native, instrumented and repeated baseline outputs and diagnostics are checked on each case. The runner also checks that a deliberately failed five-iteration call is counted.

## Results in scaling iterations

| Case | α | γ | Seed | B | R | I | S |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0](runs/0.json) | 2 | 0 | 500 | 65,373 | 68,898 | 68,913 | 68,899 |
| [1](runs/1.json) | 2 | 0 | 501 | 65,818 | 69,714 | 69,725 | 69,715 |
| [2](runs/2.json) | 5 | 0 | 500 | 84,717 | 89,630 | 89,639 | 89,628 |
| [3](runs/3.json) | 5 | 0 | 501 | 89,015 | 93,855 | 93,917 | 93,845 |
| [4](runs/4.json) | 2 | 5 | 500 | 110,849 | 115,489 | 115,504 | 115,483 |
| [5](runs/5.json) | 2 | 5 | 501 | 475,670 | 478,739 | 479,070 | 478,808 |
| [6](runs/6.json) | 5 | 5 | 500 | 237,954 | 240,965 | 240,972 | 240,970 |
| [7](runs/7.json) | 5 | 5 | 501 | 210,220 | 215,073 | 215,073 | 215,098 |
| **Primary** | | | | **1,339,616** | **1,372,363** | **1,372,813** | **1,372,446** |
| [8](runs/8.json) | 5 | 10 | 500 | 1,121,883 | 1,145,214 | 1,145,115 | 1,145,129 |
| [9](runs/9.json) | 5 | 10 | 501 | 488,295 | 496,205 | 496,157 | 496,185 |

The engineering gate required ≥10% lower total work and a positive median relative gain at identical centers, some reduction in both I and S, complete certificates and no failed controls. R required 2.44% more work overall and 4.79% more at the median of the eight relative changes. The two higher-γ cases were descriptive. All branches used grid size 16, four species, h = 0.05 and regularization h².

Every primary B, R and I arm incurred 1,296 proximal calls. R changed the guess on 688 calls. There were no iteration cap hits or non-finite fallbacks. The largest primary R versus B output total variation over steps and species was 1.36 × 10⁻¹⁴ or less. Neither a displaced JKO center nor a change of trajectory is needed to reproduce the excess work. This pilot does not identify its precise cause.

The times in the JSON are instrumented. Up to four cases shared the Cloud CPU, arm order was tied to the seed, and there were no independent timing replicates. No wall-time ranking, energy comparison, population inference or change to the production solver follows.

## Reproduction

The Cloud run used the 12 files in the manifest from commit `31feab68cff3af26f7334b2e44d44abc7018bf61`. The [historical driver](../../experiments/implicit_jko_certified_validation_2026_10_27.py) targets Python 3.14. For Python 3.12.14 the Cloud copy `experiments/m5_compat.py` added parentheses around the two exception types on line 108. Its SHA-256 was `1da1df1a626655d9f32eb192f20d83977bb41ac21c4c9c1f9b4d50f0ba50bf7d`. The Cloud subset used namespace packages outside the species package. The dependency versions were NumPy 2.3.5, SciPy 1.17.0, POT 0.9.7.post1, pydantic 2.13.4 and PyYAML 6.0.3.

Verify the source manifest from the repository root and the output manifest from this directory. For an authorized replay use `python3 -m experiments.flow_i1 INDEX` from the root with one thread per BLAS library, a 900-second limit per case, and a fresh output directory. Capture stdout, stderr and the exit code separately. Run case 0 before cases 1–9. Scripts require Python assertions. Do not overwrite the historical records.
