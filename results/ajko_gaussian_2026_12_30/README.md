# Gaussian check G1 · 30 December 2026

**Restart helped at a shared proximal step. The result depended on the step size.** At the end of the budget the restarted method reached the target on 60/80 configurations, compared with 43/80 for A-JKO and 33/80 for JKO at the same proximal step. Classical JKO at a larger step reached it on 80/80. This comparison concerns exact scalar proximal evaluations. It establishes no speedup in Kiki-Flow and makes no change to the [failed M5 verdict](../../docs/results/2026-10-30-m5-certify-verdict.md).

[Protocol in French](PROTOCOLE.md) · [Code](gaussian.py) · [Full table](output.txt) · [Bisection check](crosscheck.py) · [Checksums](SHA256SUMS)

## Design

The target is the standard normal distribution. A centered Gaussian with standard deviation x has distance W₂ = |x − 1| to that target. Its free energy is F(x) = (x² − 1)/2 − log x. The positive minimizer z of (z − b)²/2 + s F(z) solves (1 + s)z² − bz − s = 0. For 1D Gaussians the increasing transport is an affine rescaling.

Each method has a ceiling of 50 proximal evaluations per configuration. J uses b = x and s = qτ². A uses b = x + qτu with incoming scale velocity u. R rejects a proposed increase of F above 10⁻³² and pays for a fresh solve with u reset to zero, at the same s. The next velocity comes from the accepted displacement. T uses b = x and step τ. Its 20 distinct inputs occur four times each since T ignores q. These deterministic comparisons imply neither equal physical time nor equal electrical energy.

## What the energy test means

[Lee and Nitanda, Proposition 4](https://arxiv.org/html/2612.27910v1#A2.SS5) distinguish free energy from total energy H = F + u²/2. With w = (z − x)/τ, the residual of (49) in this test is

    gap = F(z) − F(x) + (w² − u²)/2 + (1/q − 1)w²/2 + (w − u)²/2.

Here the potential is quadratic, so the negative curvature term vanishes. The 1D maps on the retained domain are increasing, so the transport defect vanishes. The full inequality requires gap ≤ 0. A decrease of H alone would be insufficient. The optimality equation gives an independent identity

    gap = −[(x − z)²/2 + x/z − 1 − log(x/z)] − (1/q − 1)w²/2.

The bracket is the Bregman divergence of F. The verifier checks this identity on every in-domain inertial proposal. For a retry, u is the reset velocity. A reset changes the input state, so this check does not transfer the authors’ convergence theorem to R.

## Results

The threshold is W₂ < 0.001. An invalid center counts as failure. The [full table](output.txt) gives the error by configuration and the counts below.

| Method | Calls | Rejected | Median final W₂ | Ever below | Below at budget |
|---|---:|---:|---:|---:|---:|
| J · classical at s | 4,000 | 0 | 0.009043 | 33 | 33 |
| A · accelerated | 3,909 | 0 | 0.0004083 | 50 | 43 |
| R · restart at s | 4,000 | 342 | 1.051 × 10⁻⁹ | 60 | 60 |
| T · classical at τ | 4,000 | 0 | 4.594 × 10⁻⁹ | 80 | 80 |

A produced 709 increases in KL over 3,909 computed steps and zero violations of (49) at the declared tolerance. Two trajectories stopped before a solve because the extrapolated center was nonpositive (σ₀ = 4, q = 0.95, τ = 0.35 or 0.5). R accepted 3,658 proposals with no KL increase above tolerance. Monotonicity is enforced by construction.

R reduced the final error in 80 pairings against J and 48 against A, with 32 ties against A. T had lower final error than R in 59 pairings. Marginal medians and paired comparisons answer different questions. For the planned example (σ₀ = 4, τ = 0.35, q = 0.8), first hits cost 50, 36, 17 and 17 calls for J, A, R and T respectively.

**Variational limit.** The shifted residual z − b + sF′(z) stayed below 1.1 × 10⁻⁴⁹ in absolute value. The residual at the original center is z − x + sF′(z) = b − x in exact arithmetic. It exceeded 10⁻³² for 3,241 accepted R steps. To retain the original variational target, test momentum as an initial guess for the inner solver, keep the center fixed, and check its original objective and residuals. That experiment remains open.

## Reproduction

The initial run used Python 3.12.14 on Linux x86-64 on Codex Cloud. The second pass used 65 decimal digits and bisection on the same grid. It matched the displayed final errors within rounding tolerance and the recorded per-case rejection and KL-increase counts.

```sh
sha256sum -c SHA256SUMS
python3 gaussian.py > replay.txt
cmp output.txt replay.txt
python3 crosscheck.py
```
