# Changelog

All notable releases of `kiki-flow-research`. Dates in YYYY-MM-DD.

## [Unreleased] — 2026-12-30 (M5 documentation)

- Updated the README and erratum §16 after the merge of PR #51. The
  [M5 primary criterion failed](docs/results/2026-10-30-m5-certify-verdict.md)
  on 2026-10-30 with 50/60 certified and 60/60 required. The verdict now
  links the descriptive replay at higher budgets. Earlier entries retain
  their dates. No solver, frozen rule, paper figure or result file changed.

## [Unreleased] — 2026-11-15 (text withdrawals, issue #69)

### Changed
- `paper/main.tex`: the fitted pair-contraction rate λ̂ is withdrawn
  from the running text (§λ-mono, §Free-energy decay, Discussion
  "Potential-driven specialization"); its value is kept only in
  `ERRATUM.md` §17, with the reasons (untested grid-artefact
  hypothesis; fit on the coupled system only). The caveat that a trajectory fit does not
  establish λ-monotonicity is kept. Text only, no rerun;
  `paper/lambda_monotonicity.json` is not edited.
- `paper/main.tex`, Discussion: the claim that a decoupled baseline
  follows a qualitatively different trajectory is withdrawn (the
  ablation compares final states only); section titles of §λ-mono and
  §Free-energy decay and the status banner (now up to §17) are updated.
  `README.md` notice extended to §17. Docstring of
  `experiments/check_lambda_monotonicity.py` marks the script as a
  historical diagnostic; no code change.
- The 2026-04-22 entry below says the λ fit "supports the paper's
  exponential-convergence claim via Conger et al. Theorem 3.4". That
  claim was dropped from `paper/main.tex` on 2026-11-05 (`92e8edc`): in
  arXiv:2506.22947v2, 3.4 is a remark, the main result is Theorem 3.2,
  and a fit on three trajectories does not establish λ-monotonicity
  (`ERRATUM.md` §17). The historical entry is kept as written.

## [Unreleased] — 2026-10-28 (certified implicit JKO step, PROPOSED)

### Fixed
- The implicit entropic JKO step of PR #50 is replaced (`ERRATUM.md` §16,
  PROPOSED). It now decreases Q_h monotonically by Bregman
  majorisation-minimisation with a line search on Q_h and certifies a
  stationary point of the smoothed problem (KKT residuals at the returned
  point, no global guarantee), or raises `ImplicitJKOError`; the "F decreases"
  safeguard and the half-steps are removed. Inner Sinkhorn solves carry a
  certificate (`jko_entropic_prox_certified`, `entropic_ot`). The Turing
  term needs a declared smoothing (`T2FreeEnergy(turing_smoothing=...)`)
  for the implicit step. `run_paper` forwards `nonseparable` in all three
  branches and records the resolved solver and the certificates.
- After the review of PR #51: the stopping rule adds a log-domain residual
  (`log_tol`, default 1e-5) to the TV residual, which accepted false
  stationary points in low-mass bins; underflow and off-simplex inputs fail
  explicitly; `FreeEnergy.implicit_ready` defaults to False and is checked at
  every step; `entropic_ot` is certified by a dual / rounded-primal bracket.
- After the second review of PR #51: inner prox solves are certified in
  relative terms as well (`inner_log_tol`, 1e-9); `entropic_ot` certifies
  only a bracket widened by a rounding bound scaled to the cancelling
  terms and an underflow term (the criterion of the certificate, of the
  early stop of Sinkhorn and of Newton), refuses
  unequal masses and reversed brackets, and polishes the dual by Newton
  ascent where Sinkhorn stalls;
  `jko_entropic_prox_certified` requires a reference of mass 1;
  `JKOStep.objective_bounds` returns the bracket of Q_h; the validation
  driver isolates jobs and streams JSONL records.

### Changed
- `T2FreeEnergy` smooths the Turing term by default (`turing_smoothing=1e-5`,
  0 ≤ T − T_δ ≤ n_pairs · n · strength · δ for the Turing term T alone; the
  entropies differ too, by about 1e-10). The smoothed energy uses the
  exact entropy 0 log 0 = 0; the historical energy (`turing_smoothing=None`),
  pinned by the drivers and tests behind committed numbers, keeps the 1e-12
  floor. In the tested cases (one input, legacy split 20 steps, explicit
  step 5 steps) it reproduces main bit for bit in the same environment
  (`tests/test_legacy_t2_reproducible.py`); this restores the energy, it does
  not by itself reproduce the published numbers.

## [Unreleased] — 2026-10-27 (implicit Turing term by default)

### Changed
- The entropic slow step treats the J_sym coupling and the Turing term
  implicitly by default (`nonseparable="implicit"` in `JKOStep`,
  `FullJKOSolver`, `MLXFullJKOSolver`, `run_paper`; PI decision of
  2026-10-27, `ERRATUM.md` §15). The explicit treatment, which is not
  dissipative for γ ≥ 10 (§14), stays available and is pinned by every
  driver behind a committed number.
- The implicit fixed point now stops when two successive outputs agree
  (1e-9 in TV).

### Added
- `JKOStep(nonseparable=..., fp_iter, fp_damping, fp_tol, max_halvings)`
  and `prox_tol` forwarding in the full solvers (PR #50), with the
  dissipation check `experiments/turing_implicit_check_2026_10_27.py`.

## [Unreleased, earlier] — 2026-10-25 (entropic JKO default, excess over Gibbs)

### Changed (breaking for the rigorous path)
- The "rigorous" slow step is now the entropic JKO step of F
  (`FullJKOSolver` / `MLXFullJKOSolver` / `JKOStep(apply_w2_prox=True)`
  default `scheme="jko_entropic"`, Sinkhorn reg = h² unless `epsilon` is
  given) and `MultiscaleLoop` / `run_paper` reinject the JKO output into
  the particles by default (`reinject=True`). PI decision of
  2026-10-25; `ERRATUM.md` §13. The fast path (Euclidean descent without
  prox, also used by T1/T3) is unchanged.
- `scheme="legacy_split"` (with `reinject=False`) stays available and
  documented; every experiment and script that reproduces a committed
  number before 2026-10-25 pins it explicitly.
- Specialisation is reported as the excess over the Gibbs equilibrium
  of the potentials (gap − gap_Gibbs, bootstrap CI over seeds);
  `paper/main.tex` (abstract, §5, conclusion) and `README.md` reworded:
  no claim of emergent specialisation in the regime studied (excess
  −0.39 [−0.42, −0.36] bits at (10, ·, 0)). PDF not rebuilt.

### Added
- `JKOStep(scheme="jko_entropic")`, `FreeEnergy.kl_prox_log`,
  `wasserstein_ops.jko_entropic_prox`, `MultiscaleLoop(reinject=...)`
  (PR #45); JKO step identification note and check (PR #40);
  specialisation sweep under the entropic step (PR #46);
  `experiments/excess_over_gibbs_2026_10_25.py`;
  `experiments/paper_scale_jko_entropic_2026_10_25.py`.

## [Unreleased, earlier] — 2026-10-25 (ε sweep, phase 0 truth pass)

### Added
- ε sweep of the rigorous specialisation gap, ε ∈ {0.01, 0.02, 0.05}
  as the Sinkhorn regularisation only, 5 seeds, two configurations
  (PR #27, `results/eps_sweep_2026_10_25/`, electron-server). The gap
  moves by ≤ 0.04 bits while the fast − rigorous difference is
  0.41–0.80 bits: the Sinkhorn temperature does not explain the
  discrepancy; the residual cause is not isolated. `ERRATUM.md` §11,
  validated by the PI.

### Changed
- Documentation aligned with the repository state (issues #28, #33):
  latest tag `paper-v0.13-draft`; test count and coverage quoted as
  measured by CI (333 collected, 87 % on 2026-10-25) instead of a fixed
  "93 tests, 95 %"; rigorous-path timings from the corrected reruns
  (the 84 min timed the defective prox); single-author byline in
  `CITATION.cff`, `CONTRIBUTORS.md`, `pyproject.toml`; Zenodo DOIs
  10.5281/zenodo.23619954 (v0.12) and 10.5281/zenodo.23636477 (v0.13)
  cited in `README.md`, `CITATION.cff`, `ERRATUM.md`.
  `docs/ANNOUNCE.md` marked superseded. `ERRATUM.md` status header
  covers §9–§11; §6 and §8.5 record the published releases. No code or
  result file changes.

## [paper-v0.13-draft] — 2026-10-25

Tag `c484b7d`; Zenodo 10.5281/zenodo.23636477. `paper-v0.12-draft`
(`e17d115`, 2026-10-24; Zenodo 10.5281/zenodo.23619954) tagged the
erratum reruns listed under the 2026-10-24 entries below.

### Fixed
- `FullJKOSolver` / `MLXFullJKOSolver` forward `epsilon` to the W2 prox
  as the Sinkhorn regularisation (`JKOStep(reg=…)`, PR #25). The prox
  had run at reg = h = 0.05 whatever ε was configured; the paper states
  ε = 0.01. Rigorous runs rerun at ε = 0.01 (`paper_rigorous_fixedeps/`,
  `paper/erratum_2026_10_24_reg/`,
  `paper/rigorous_specialisation_wide_2026_10_24_reg/`): paper-scale
  KL(rigorous‖fast) 0.272 ± 0.014 nats, rigorous specialisation gap
  1.46 ± 0.05 bits. `ERRATUM.md` §9.
- `max_iter` forwarded to the prox (`JKOStep(prox_n_iter=…)`, PR #26);
  100 Dykstra iterations had run instead of 1000. No reported number
  changes (max |Δ gap| 8.6e-6 bits). `ERRATUM.md` §10.

## [Unreleased] — 2026-10-24 (drift trigger defaults)

### Changed
- `DriftTrigger` defaults are now `threshold_on=0.07`,
  `threshold_off=0.05`, no cooldown (PI decision). Sweep on synthetic
  traces: about 6 fires/yr instead of 121 for the old 0.05 memoryless
  trigger, recall 0.99, mean delay 0.76 tick. To be recalibrated on a
  recorded Aeon trace. `threshold_off=None` restores the old behaviour;
  `threshold <= 0.05` without an explicit `threshold_off` now raises.
- `should_fire` warns (`RuntimeWarning`) when hysteresis or cooldown
  state is kept in memory only (`state_path=None`).

### Fixed
- `save_checkpoint` now writes `known_concepts` and `run_once` fills it
  (previous set plus the current Aeon window). The manifest had no such
  field, so the drift rate computed from `latest.json` was always 1.0.
  Older manifests read as an empty set (one rate-1.0 check, then the
  next run seeds the field).

## [Unreleased] — 2026-10-24 (drift trigger hysteresis)

### Added
- `DriftTrigger`: optional `threshold_off` (hysteresis), `cooldown_s`
  and `state_path` (persisted armed flag for one-process-per-tick cron),
  plus `drift_rate()` / `update()`. Defaults keep the legacy behaviour.
- `scripts/drift_trigger_sweep.py`: fires / recall / detection delay
  over synthetic drift traces.

## [Unreleased] — 2026-10-24 (erratum reruns)

### Changed
- Reran the prox-dependent runs with the corrected `prox_w2` (macM1,
  MLX on CPU, 5 seeds; new files only). Fast vs rigorous now differ
  by KL 0.218 ± 0.026 nats (reduced setup) and 0.262 ± 0.014 nats
  (paper scale), not 0.000638. The rigorous run takes 12 min 42 s on
  CPU. The ε-sweep is re-measured (0.67 nats at ε = 0.1).
- Fig. 1 is replaced by per-species mean position and entropy over
  slow steps (`make_species_moments`). The old phase portrait plotted
  a constant.
- `paper/main.tex`: rigorous-path sections rewritten with the new
  numbers, KL in nats, and the fast-path scope stated. `main.pdf` is
  not regenerated (no LaTeX toolchain on the compute hosts).

## [Unreleased] — 2026-10-24 (erratum)

### Retracted
- The "native MLX Sinkhorn accelerates the rigorous path by 5× /
  5.13×" claim. `bench/sinkhorn_backend_bench.jsonl:1` timed the
  defective `mlx_prox_w2` (fixed in PR #16) against the pre-`ffee5d9`
  POT prox. With the corrected operator MLX is slower at the paper grid
  sizes (NumPy/MLX = 0.10 at n = 16, 0.15 at n = 64) and faster only
  from n ≈ 1024. See `ERRATUM.md`.

### Added
- `ERRATUM.md`: dependency map of every claim built on the old POT or
  MLX prox, a one-seed spot-check, rerun costs and open PI decisions.
- `experiments/erratum_2026_10_24_spot_prox.py`: the spot-check.

## [Unreleased] — 2026-06-04 (external-review experiment pass)

### Fixed
- `prox_w2` was a **fake proximal operator**: its gradient term
  `transport @ cost_matrix.diagonal()` was identically zero (the
  sqeuclidean self-distance diagonal is null), degenerating the JKO
  step into pure anti-KL repulsion. The ε-sweep was therefore measuring
  a constant parasitic floor (~10.48), invariant in ε — not the
  entropic bias. Replaced with the **true entropic W2 proximal
  operator** (Peyré: Dykstra scaling on the Gibbs kernel), validated
  against finite differences and a Gaussian-variance contraction test
  (`kiki_flow_core/wasserstein_ops.py`, `tests/test_wasserstein_ops.py`;
  commit `ffee5d9`).

### Added
- **E1** (`experiments/e1_epsilon_sweep_var.py`): ε→0 OU sweep. With the
  fixed prox, `Var(ρ_K)` now decreases **monotonically** toward the
  exact reference `T(x)=x/(1+τ)`; the invariant parasitic floor is gone.
  Caveat: low-reg runs needed a grid refinement (Gibbs-kernel underflow).
- **E1b** (`experiments/e1b_peyre_bias_preregistered.py`,
  commit `539076c`): pre-registered OU test. The parasitic diffusion is
  the **real entropic Peyré model bias, not a grid artefact** —
  grid-invariant (321→4001 pts: 0.000 % change), no-entropy null
  `Var* ≈ 2.8e-15`. Pre-spec slope band [0.45, 0.55] honestly
  **REFUTED at τ=1** (measured slope 0.60, R²=1.00), then reconciled as a
  finite-step fixed point `Var* = (ε/τ)·g(τ)` with `g(τ)→0.5` as τ→0,
  recovering the textbook `0.5 = ε/(2τ)` (Peyré 2015). No HARKing.
- **E2** (`experiments/e2_poc_preconditions.py`): propagation-of-chaos
  preconditions are met only **conditionally** (entropy-dominated
  regime). Convexity on the simplex tangent (worst eig 2.831 > 0,
  L ≈ 18.5, Bakry–Émery LSI ≥ 2.831) is supplied entirely by the
  strongly-convex KL term; the symmetric coupling `J_sym` is indefinite
  (min eig −0.288), so convexity is **not uniform** and no uniform
  log-Sobolev constant holds. The "rigorous proxy" label stays qualified.

### Changed
- `REVIEW.md` / `EXPERIMENT-BACKLOG.md`: external-review open questions 1
  and 4 resolved (E2, E1/E1b); "exact-Wasserstein rigorous proxy" framing
  re-read as entropic-regularized JKO with a quantified, qualified bias.

## [Unreleased] — 2026-04-22 (post v0.7, refactor wave)

### Added
- `T2FreeEnergy` now splits its coupling matrix into symmetric and
  antisymmetric parts at init time (`_J_sym`, `_J_asym`). New helpers
  `_grad_conservative(rhos)`, `_drift_nonconservative(rhos)`, and
  public `coupling_drive(rhos)` isolate the conservative gradient
  piece (from `J_sym`) from the non-conservative drift (from
  `J_asym`). Rationale: the Levelt-Baddeley coupling is 31 %
  asymmetric in Frobenius (`||J_asym||_F / ||J||_F = 0.314`), so the
  historical `Σ J[i,k] ⟨ρ_i, ρ_k⟩` term is the gradient of a scalar
  only through its symmetric part; the antisymmetric part is a pure
  non-conservative drift that cannot arise from any scalar
  functional.
- `SeparableEnergy` ablation baseline in
  `kiki_flow_core/track2_paper/paper_f_separable.py`. Implements
  `F_sep(ρ) = Σ_i ⟨ρ_i, V_i⟩ + Σ_i KL(ρ_i ‖ π_i)` with zero
  inter-species coupling and zero Turing cross-diffusion. Used to
  quantify the fraction of specialization attributable to the J
  coupling versus the per-species potential/entropy machinery alone.
- `CanonicalSpecies.coupling_variant` constructor argument
  (`"dell"` default, `"levelt"` alternative). The historical YAML
  carried a Dell 1986-style matrix (direct `sem → lex = 0.60`
  bypass), not Levelt 1999; the new `levelt_baddeley_coupling.yaml`
  reinstates the syntactic detour (`sem → syn = 0.45`,
  `syn → lex = 0.40`, `sem → lex` direct reduced to `0.10`). Both
  variants preserve the Baddeley phonological backedge
  (`phono → lex = 0.30`). Default `"dell"` keeps existing sweeps
  numerically unchanged.
- `experiments/check_lambda_monotonicity.py` — numerical check of
  the Conger-Hoffmann-Mazumdar-Ratliff 2025 λ-monotonicity condition
  (arXiv 2506.22947). Fits `log d(t) ~ log d(0) - 2 λ̂ · t` on the
  Sinkhorn-divergence trajectories of paired random initial
  conditions. Empirical: `λ̂ = 67.79 ± 3.78` (std/mean 5.6 %) across
  3 seed pairs at `h = 0.002`, `n_inner = 1`; classification
  `λ-monotone`. Supports the paper's exponential-convergence claim
  via Conger et al. Theorem 3.4.
- New tests: `tests/test_j_split_identity.py` (4),
  `tests/track2_paper/test_separable_energy.py` (3),
  `tests/test_coupling_variants.py` (4 parametrized),
  `tests/test_lambda_monotonicity_shape.py` (1 smoke).
- `scripts/diagnose_coupling_modes.py` and
  `scripts/hyperparam_sweep_coupling_modes.py` — 5-mode
  ablation tooling. The 45-point sweep (3 `alpha` x 3 `beta` x
  5 modes x 5 seeds) writes `paper/hyperparam_sweep_coupling_modes.json`
  plus a 5-panel heatmap and a grouped barplot under
  `paper/figures/coupling_modes_*.png`, with a concise
  `paper/coupling_modes_summary.md`. Runtime 220 s on GrosMac M5.
  Headline finding: at the canonical `(alpha=10, beta=1)` point the
  five coupling modes span only `0.007` bits of mean entropy --
  `separable` (`1.9612`) < `{symmetric,full}-dell` (`1.9675`) <
  `{symmetric,full}-levelt` (`1.9687`). `symmetric-*` and `*-full`
  modes coincide to six decimals, confirming that the antisymmetric
  drift is absorbed into the scalar energy path only via `J_sym`.
- `paper/lambda_monotonicity.json` — snapshot of the
  empirical Conger--Hoffmann fit results cited from
  Section~3 of the paper. `paper/main.tex` Section~3 rewritten
  to expose the canonical `J = J_sym + J_asym` decomposition,
  to name the Dell and Levelt coupling topologies as
  first-class variants (cf. the two YAML files under
  `kiki_flow_core/species/data/`), to formalise the Baddeley
  phonological loop as a non-linear non-conservative drift
  (`eq:phono-drift`), and to report the empirical
  `lambda_hat = 67.79 +/- 3.78`. Sections~4 and 5 rewritten to
  match: Section~4 clarifies that the current solver integrates
  `b_phono` but not `b_asym` (future work), adds an ablation
  tooling bullet, and updates the test count to 256. Section~5
  gains `sec:coupling-ablation` (5-mode table + figure) and
  re-labels the free-energy-decay subsection as
  `sec:exp-lambda` with the three-seed-pair lambda fit. New bib
  entries: `dell1986`, `levelt1999`, `baddeley1992working`,
  `conger2025monotone`, `gallouet2017splitting`.
- `PERFORMANCE.md` — single-page consolidation of every measured
  performance and quality number reported in the paper, with source
  files and reproduction commands for each entry.
- `.github/workflows/reproducibility.yml` — weekly schedule
  (Monday 07:00 UTC) + `workflow_dispatch` re-runs the deterministic
  scripts and verifies structural keys on the output JSONs.
- Tests: `tests/track2_paper/test_mlx_full_jko_solver.py` (3),
  `tests/test_species_hybrid_edges.py` (4),
  `tests/test_module_error_paths.py` (5). Exercises MLXFullJKOSolver,
  MixedCanonicalSpecies init branches, and error paths in scheduler /
  phonological loop / advection-diffusion.

### Renamed
- `OrthoSpecies` → `CanonicalSpecies`. The "Ortho" prefix suggested
  an L² orthogonality that was never imposed; the class is simply a
  canonical four-species decomposition (phono, lex, syntax, sem) on
  a shared spatial grid. The rename is a clean cut, no
  backward-compatibility alias.
- `HybridSpecies` → `MixedCanonicalSpecies`. The `P[canonical, stack]`
  projection is row-stochastic (each canonical species is a convex
  combination of stacks), not an orthogonal decomposition.
- File `kiki_flow_core/species/ortho_baddeley_levelt.py` →
  `kiki_flow_core/species/canonical_species.py`.
- File `kiki_flow_core/species/hybrid_ortho_stacks.py` →
  `kiki_flow_core/species/mixed_canonical_stacks.py`.
- Historical YAML renamed
  `levelt_baddeley_coupling.yaml` → `dell_baddeley_coupling.yaml`
  (its matrix is phenomenologically Dell 1986); the new
  `levelt_baddeley_coupling.yaml` carries the canonical Levelt matrix.
- Test file `tests/test_species_ortho.py` → `tests/test_species_canonical.py`.

### Changed
- `T2FreeEnergy.value()` routes the bilinear coupling through
  `J_sym`; scalar output is bit-for-bit unchanged because
  `Σ_{i,k} J_asym[i,k] ⟨ρ_i, ρ_k⟩ = 0` identically.
- Test suite: 103 → 256 (+12 from this refactor wave, the remainder
  from prior [Unreleased] and v0.7 additions). Coverage: 93 → 94 %.
- Removed `README.md.backup` (accidentally committed temp file).

## [paper-v0.7-draft] — 2026-04-18

### Added
- `scripts/fast_vs_rigorous_kl.py` — measures KL divergence between
  fast-path and rigorous-path final distributions on matched seeds.
- `paper/fast_vs_rigorous_kl.json` — records KL per seed + aggregate.

### Changed
- Paper §5.2 replaces the qualitative "trajectories are qualitatively
  similar" with a measured mean KL of $6.4 \times 10^{-4}$ bits (5
  seeds, max $9.4 \times 10^{-4}$), confirming fast path is within
  $\sim 0.06\%$ of rigorous path.

## [paper-v0.6-draft] — 2026-04-18

### Added
- `scripts/cl_benchmark_ewc.py` with `EWCTaskF` class.
- Analytical Fisher diagonal $F_i = 2 + \lambda_{\text{KL}} / \rho_i$.
- `paper/cl_benchmark_ewc.json`; `paper/figures/fig5_cl_gap_ewc.{png,pdf}`.

### Changed
- Paper §5 CL section rewritten: 3-arm comparison (without / naive /
  EWC). EWC restores task2 $60\times$ vs naive.
- Abstract adds a fourth claim (iv) on the stability/plasticity
  trade-off and Fisher resolution.

## [paper-v0.5-draft] — 2026-04-18

### Added
- `scripts/hyperparam_sweep_dense.py` — 72-config sweep.
- `kiki_flow_core/track2_paper/mlx_wasserstein.py` `mlx_prox_w2`.
- `kiki_flow_core/track2_paper/full_jko_solver.py` `MLXFullJKOSolver`.
- `JKOStep` strategy-pattern `prox_fn` parameter for MLX/POT switching.
- `sinkhorn_backend = Literal['pot', 'mlx']` flag on `run_paper`.
- `tests/track2_paper/test_mlx_prox_w2.py` (5 tests incl. POT parity).
- `paper/figures/fig6_heatmap.{png,pdf}` entropy landscape.
- `bench/sinkhorn_backend_bench.jsonl` with measured $5.13\times$
  MLX-over-POT speedup on GrosMac M5. **Retracted 2026-10-24** (both
  sides timed a defective prox; see `ERRATUM.md`).

### Changed
- Best specialization point moves to $(\alpha, \beta, \gamma) = (10, 1, 0)$
  with gap $2.04$ bits (51 % below max) vs $1.40$ bits in the coarse
  sweep.
- Abstract and experiments updated; issues #3 closed, #2 fully closed.

## [paper-v0.4-draft] — 2026-04-18

First releasable paper with measured data on every figure.

### Added
- `scripts/cl_benchmark.py` — 3-task distributional continual-learning
  proxy, 5 seeds, produces the real fig5.
- `scripts/epsilon_sweep.py` — measured Sinkhorn entropic bias across
  5 epsilon values on a smooth peaked prox problem.
- `scripts/hyperparam_sweep.py` — 27-configuration sweep over
  `(alpha, beta, gamma)` surfacing the best specialization point.
- `scripts/dump_hybrid_pairs.py` — Mode-A trajectory generator at
  `state_dim=128` for the T3 surrogate retrain.
- `kiki_flow_core/track3_deploy/weights/v0.2-d128.safetensors` —
  surrogate matched to a 32-stack × 4-ortho micro-kiki state.
- `kiki_flow_core/track2_paper/mlx_particle_simulator.py` and
  `mlx_wasserstein.py` — Metal-backed alternatives to the numpy/POT
  defaults (simulator gives 2.6× speedup; Sinkhorn is scaffolded).
- `save_trajectories` and `make_all_figures` flags on `run_paper`.
- `_aggregate_rho_stats` reporting peak amplitude, Shannon entropy,
  and peak-index statistics per species across seeds.
- Five figure generators invoked end-to-end (fig1 phase portraits,
  fig2 F-decay, fig3 Turing profiles, fig4 KL vs epsilon, fig5 CL gap).
- Shared matplotlib `rcParams` for consistent serif 11 pt paper figures.
- `docs/superpowers/patches/` — two unified-diff patches and a
  reference implementation for micro-kiki integration.
- `paper/main.tex` + compiled `main.pdf` (~480 KB) with four related-
  work paragraphs, honest mixed-sign findings, reproducibility
  statement, acknowledgments.
- `bench/T3_latency.jsonl` — SLO latency records for both v0.1 and
  v0.2-d128 surrogate variants.
- Public `README.md`, `LICENSE` (MIT), `CONTRIBUTING.md`.

### Changed
- Abstract rewritten twice for honesty: first to remove unverified
  overclaims, then again to report the measured specialization gap.
- Related-work section expanded from four 1-sentence citations to
  four paragraphs covering psycholinguistics, Wasserstein flows,
  continual learning, and neuromorphic mean-field inference.
- Visibility flipped to public on 2026-04-18.

### Known limitations
- fig5 is a distributional proxy, not a full LLM continual-learning
  benchmark (issue #1).
- Hyperparameter sweep is coarse; EWC-style refinement pending
  (issue #2).
- Rigorous JKO path is CPU-bound via POT (issue #3).
- End-to-end micro-kiki integration still requires a small
  upstream refactor (issue #4).

## [paper-v0.3-draft] — 2026-04-17

- Measured Sinkhorn epsilon sweep (replaces synthetic fig4).
- 27-config hyperparameter sweep surfacing the specialization regime.
- Abstract updated with quantitative specialization finding.

## [paper-v0.2-draft] — 2026-04-17

- Five figures (two real, two synthetic placeholders, one panel) +
  aggregate rho statistics (entropy, peak, peak-index).
- Related-work section expanded.
- Trajectory persistence in `paper_run.py`.
- Honest abstract restatement + reproducibility statement +
  acknowledgments paragraph.

## [paper-v0.1-draft] — 2026-04-17

- First compiled `main.pdf` with five phase portraits (one per seed).
- Scaffolded Experiments, Discussion, Conclusion sections.

## [track3-v0.1] — 2026-04-17

- `track3_deploy/` — pure-NumPy neural surrogate (`NeuralSurrogate`),
  MiniLM query encoder (`QueryEncoder`) with stub fallback, streaming
  runner (`StreamingRunner`), JAX-based training (`SurrogateTrainer`),
  latency microbench with p50 < 25 ms / p99 < 100 ms CI gates.
- Public API exposed at `kiki_flow_core.*`.

## [track2-v0.1] — 2026-04-17

- `track2_paper/` — `ParticleSimulator`, `FullJKOSolver`,
  `T2FreeEnergy` (4-term functional), `MultiscaleLoop`, 5 figure
  generators, `paper_run` driver.
- PCA projection helper for Aeon embeddings.

## [track1-v0.1] — 2026-04-17

- `track1_perf/` — `T1FreeEnergy` (phenomenological 3-term),
  `EulerianGridSolver`, `DriftTrigger`, `offline_consolidator` CLI,
  checkpoint I/O via safetensors.

## Earlier (unreleased) commits — 2026-04-17

- Bootstrap: `pyproject.toml`, pre-commit hooks, CI workflow,
  pytest + coverage + ruff + mypy strict.
- `kiki_flow_core/` shared core: `FlowState` (Pydantic v2),
  `JKOStep`, `wasserstein_ops` (prox_w2, w2_distance, Sinkhorn),
  `CanonicalSpecies` (Levelt-Baddeley coupling from YAML),
  `MixedCanonicalSpecies` (4 × N projection), `AdvectionDiffusion`,
  `ScaffoldingScheduler`, `PhonologicalLoop`, `hooks` (Aeon, MoE,
  Routing with circuit breaker), `telemetry` (JSON logger +
  Prometheus metrics), end-to-end smoke + double-run determinism.
- 56 core tests passing, 95 % coverage.
