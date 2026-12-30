"""I1 engineering pilot. Run in one isolated process per case, on Codex Cloud."""

import hashlib
import json
import sys
import time
from unittest.mock import patch

import numpy as np

if sys.version_info >= (3, 14):  # noqa: UP036 - Cloud also runs 3.12
    from experiments import implicit_jko_certified_validation_2026_10_27 as m
else:
    from experiments import m5_compat as m
from kiki_flow_core import wasserstein_ops as w
from kiki_flow_core.state import assert_invariants

CASES = [(a, g, 0.05, seed) for g in (0, 5) for a in (2, 5) for seed in (500, 501)] + [
    (5, 10, 0.05, seed) for seed in (500, 501)
]
CORE = w._entropic_prox_core
STEP = m.JKOStep.step
DELTA, STEPS, MIN_STREAK = 1e-5, 3, 3
KEYS = [
    "status",
    "outer_iterations",
    "prox_calls",
    "kkt_residual",
    "log_residual",
    "inner_max_residual",
    "inner_max_log_residual",
    "Q_final",
    "Q_explicit",
]


def digest(state):
    h = hashlib.sha256()
    for name in sorted(state.rho):
        h.update(name.encode())
        h.update(state.rho[name].tobytes())
    return h.hexdigest()


class Meter:
    def __init__(self, state, beta):
        self.beta = beta
        self.names = {id(v): k for k, v in state.rho.items()}
        self.hist = {}
        self.streak = self.anchored = 0
        self.cap_hits = self.shadow_work = self.shadow_fail = 0
        self.shadow_tv = self.max_delta = 0.0
        self.calls = self.work = self.failed = self.active = self.fallback = 0

    def __call__(self, *args):
        f, ref, h, support, cap, reg, tol, mtol, start, ltol = args
        name = self.names[id(ref)]
        prev, last = self.hist.get(name, (None, None))
        assert start is last
        guess = start
        if prev is not None and self.beta and self.streak >= MIN_STREAK:
            delta = last - prev
            weight = 0.5 if self.beta == "shadow" else self.beta
            guess = last + weight * (delta - delta.mean())
            if np.isfinite(guess).all():
                self.active += int(not np.array_equal(guess, last))
                if self.beta != "shadow":
                    start = guess
            else:
                guess = start
                self.fallback += 1
        out, info = CORE(f, ref, h, support, cap, reg, tol, mtol, start, ltol)
        if self.beta == "shadow":
            alt, extra = CORE(f, ref, h, support, cap, reg, tol, mtol, guess, ltol)
            self.shadow_work += extra["iterations"]
            self.shadow_fail += int(not extra["converged"])
            self.shadow_tv = max(self.shadow_tv, float(abs(alt - out).sum()) / 2)
        self.cap_hits += int(info["iterations"] == cap)
        self.max_delta = max(self.max_delta, info["last_delta"])
        self.calls += 1
        self.work += info["iterations"]
        self.failed += int(not info["converged"])
        self.hist[name] = last, info["log_b"]
        return out, info


def one(jko, state, beta):
    assert_invariants(state)
    center = digest(state)
    meter = Meter(state, beta)
    raw_map = jko._map

    def measured(st, lin, reference, weight, stats):
        meter.streak = meter.streak + 1 if weight == 0 else 0
        meter.anchored += int(weight > 0)
        return raw_map(st, lin, reference, weight, stats)

    with (
        patch.object(w, "_entropic_prox_core", meter if beta is not None else CORE),
        patch.object(jko, "_map", measured if beta is not None else raw_map),
    ):
        t = time.perf_counter()
        out = STEP(jko, state)
        seconds = time.perf_counter() - t
    assert_invariants(out)
    assert state.tau + 1 == out.tau and digest(state) == center
    info = jko.last_info
    if beta is not None:
        assert meter.calls == info["prox_calls"] + meter.failed
        assert meter.failed == int(info["status"] == "inner_not_converged")
        assert info["ot_calls"] == 0
    row = {k: info.get(k) for k in KEYS}
    row.update(
        center=center,
        end=digest(out),
        seconds=seconds,
        calls=meter.calls,
        work=meter.work,
        active=meter.active,
        fallback=meter.fallback,
        failed=meter.failed,
        F_in=jko.f_functional.value(state),
        F_out=jko.f_functional.value(out),
    )
    row.update(cap=meter.cap_hits, delta=meter.max_delta, anchored=meter.anchored)
    if beta == "shadow":
        row.update(sw=meter.shadow_work, sf=meter.shadow_fail, stv=meter.shadow_tv)
    return out, row


def autonomous(case, beta):
    before, after, rows = [], [], []

    def step(jko, state):
        before.append(state)
        out, row = one(jko, state, beta)
        rows.append(row)
        after.append(out)
        return out

    with patch.object(m.JKOStep, "step", step):
        data = m.certify_job(*case)
    assert [r["status"] for r in rows] == [r["status"] for r in data["steps"]]
    return before, after, rows


def tv(a, b):
    return max(float(abs(a.rho[k] - b.rho[k]).sum()) / 2 for k in a.rho)


def test_failed_cost():
    ref = np.array([0.5, 0.5])
    state = m.state_of({"x": ref})
    meter = Meter(state, 0.5)

    def prox(lp, tau):
        return (lp + tau * np.log(np.array([0.8, 0.2]))) / (1 + tau)

    with patch.object(w, "_entropic_prox_core", meter):
        try:
            w.jko_entropic_prox_certified(
                prox, ref, 1e-4, np.array([[0.0], [0.01]]), reg=1e-8, n_iter=5
            )
        except w.SinkhornNotConvergedError:
            assert (meter.failed, meter.work) == (1, 5)
            return
    raise AssertionError("missing inner failure")


def run(index):
    case = CASES[index]
    a, g, h, _ = case
    if index == 0:
        test_failed_cost()
    native = autonomous(case, None)[2]
    if index % 2:
        _, out_i, rows_i = autonomous(case, 0.5)
    states, out_b, rows_b = autonomous(case, 0)
    shadow = autonomous(case, "shadow")[2]
    for x, y, z in zip(native, rows_b, shadow, strict=True):
        for k in [*KEYS, "center", "end", "F_in", "F_out"]:
            assert str(x[k]) == str(y[k]) == str(z[k])
        assert z["work"] == y["work"]
        y.update({k: z[k] for k in ["sw", "sf", "stv"]})
    if not index % 2:
        _, out_i, rows_i = autonomous(case, 0.5)
    replay = m.JKOStep(
        m.problem(16, a, g), h, m.support(16), scheme="jko_entropic", on_failure="warn"
    )
    rows_r = []
    for state, base, row in zip(states, out_b, rows_b, strict=True):
        alt, r = one(replay, state, 0.5)
        assert r["center"] == row["center"]
        r["tv"] = tv(base, alt)
        rows_r.append(r)
        if r["status"] != "converged":
            break
    assert rows_i[0]["center"] == rows_b[0]["center"]
    for k in [*KEYS, "work", "active", "end"]:
        assert str(rows_r[0][k]) == str(rows_i[0][k])
    for j, alt in enumerate(out_i):
        if j < len(out_b):
            rows_i[j]["tv"] = tv(out_b[j], alt)
    result = dict(index=index, case=case, native_repeat=True, B=rows_b, R=rows_r, I=rows_i)
    emit(result)


def emit(result):
    for arm in (result[k] for k in "BRI"):
        for row in arm:
            for k, v in row.items():
                if isinstance(v, float) and not np.isfinite(v):
                    row[k] = None
    print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert m.DELTA == DELTA and m.N_STEPS == STEPS
    run(int(sys.argv[1]))
