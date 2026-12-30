# Agent handoff · numerical claims and consolidation

The repository has three tracks: T1 performance, T2 paper reproduction and T3 deployment. This note does not change their scientific verdicts.

## Before extending a claim

**Update, 2026-12-30.** [M5 failed](results/2026-10-30-m5-certify-verdict.md)
at the original budgets (50/60 configurations certified at γ ≤ 30,
60/60 required). The [secondary replay](../results/m5_secondary_2026_10_30/ANALYSIS.md)
is descriptive. Keep the primary count intact. The solver merge, the
certification test and a paper-scale recomputation are distinct decisions.
The last remains on hold pending an investigator decision.

For the [separate Gaussian check G1](../results/ajko_gaussian_2026_12_30/README.md),
distinguish the moving proximal center from the original one. Its
energy law and evaluation budget are specific to that check.

Read `ERRATUM.md` first. It lists the withdrawn claims and corrected outputs. For paper changes, use the corrected solver and a named output directory. Keep the published seeds and track boundaries. Do not edit generated statistics or paper JSON by hand.

## Validation path

For T2, run `uv run python -m track2_paper.paper_run` with an explicit output directory, then compare its statistics with the golden fixtures. For shared-core changes, run the focused golden tests and the configured suite. T1 and T3 have separate entry points and invariants. The memory-consolidation framing does not establish a behavioral or energy benefit.

## Reading guide · 2026-12-28

```mermaid
flowchart TD
    A["Identify the solver path"] --> B["Fast implementation"]
    A --> C["Rigorous proximal step"]
    B --> D["Check its own invariants"]
    C --> E["Match the erratum and rerun files"]
```

[Back to the README](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
