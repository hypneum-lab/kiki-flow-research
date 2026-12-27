# Agent handoff · numerical claims and consolidation

The project remains organized around T1 performance, T2 paper reproduction, and T3 deployment. This note does not reopen the workshop or change any scientific verdict.

## Before extending a claim

Read `ERRATUM.md` first. The historical draft and its generated files retain their provenance but do not reinstate withdrawn claims. For paper changes, use the corrected solver and named output directory. Do not edit generated statistics or paper JSON by hand. Preserve the published seed list and each track boundary.

## Validation path

For T2, use `uv run python -m track2_paper.paper_run` with an explicit output directory and inspect the generated stats against the golden fixtures. For shared-core changes, run the focused golden tests and the configured full suite when the environment permits. For T1/T3, keep the separate track entry point and invariants. A memory-consolidation framing alone does not establish a behavioral or energetic benefit.
