"""G1: deterministic centered Gaussian comparison. Python 3.11+, stdlib."""

import hashlib
from decimal import Decimal, getcontext
from itertools import product
from pathlib import Path
from statistics import median

getcontext().prec = 50
EPS = Decimal("1e-32")
GOAL = Decimal(".001")
BUDGET = 50
ARMS = "JART"
SIGMA = list(map(Decimal, [".25", ".5", ".8", "2", "4"]))
TAU = list(map(Decimal, [".1", ".2", ".35", ".5"]))
Q = list(map(Decimal, [".4", ".6", ".8", ".95"]))
EXAMPLE = Decimal(4), Decimal(".35"), Decimal(".8")


def kl(x):
    return (x * x - 1) / 2 - x.ln()


def prox(b, s):
    return (b + (b * b + 4 * s * (1 + s)).sqrt()) / (2 * (1 + s))


def residual(x, b, s):
    return x - b + s * (x - 1 / x)


def reference(b, s):
    lo, hi = Decimal(0), b + 2
    for _ in range(145):
        z = (lo + hi) / 2
        if residual(z, b, s) > 0:
            hi = z
        else:
            lo = z
    return (lo + hi) / 2


def run(key, arm):
    x, tau, q = key
    s = tau if arm == "T" else q * tau * tau
    v = Decimal(0)
    out = dict(
        reject=0,
        accepted=0,
        up=0,
        kkt=Decimal(0),
        original=Decimal(0),
        changed=0,
        first=0,
        relapse=0,
        eq49=0,
        total_up=0,
        gap=Decimal("-Infinity"),
        domain=0,
        calls=0,
        event=None,
    )
    retry = False
    inertial = arm in "AR"
    for call in range(1, BUDGET + 1):
        u = v if inertial and not retry else Decimal(0)
        b = x + q * tau * u
        if b <= 0:
            out["domain"] = 1
            break
        z = prox(b, s)
        out["calls"] += 1
        if key == EXAMPLE:
            assert abs(z - reference(b, s)) < EPS
        station = abs(residual(z, b, s))
        orig = abs(residual(z, x, s))
        assert station <= EPS and abs(orig - abs(b - x)) <= EPS
        out["kkt"] = max(out["kkt"], station)
        diff = kl(z) - kl(x)
        if arm == "R" and diff > EPS:
            assert not retry
            out["reject"] += 1
            retry = True
            continue
        w = (z - x) / tau
        if inertial:
            dk = (w * w - u * u) / 2
            gap = diff + dk + (1 / q - 1) * w * w / 2 + (w - u) ** 2 / 2
            out["gap"] = max(out["gap"], gap)
            out["eq49"] += int(gap > EPS)
            out["total_up"] += int(diff + dk > EPS)
            if diff > EPS and out["event"] is None:
                out["event"] = (call, diff, dk, diff + dk, gap)
        out["accepted"] += 1
        out["up"] += int(diff > EPS)
        out["changed"] += int(orig > EPS)
        out["original"] = max(out["original"], orig)
        x, v, retry = z, w, False
        if abs(x - 1) < GOAL and not out["first"]:
            out["first"] = call
        if abs(x - 1) >= GOAL and out["first"]:
            out["relapse"] = 1
    assert out["calls"] == out["accepted"] + out["reject"]
    out["err"] = Decimal("Infinity") if out["domain"] else abs(x - 1)
    out["kl"] = kl(x)
    return out


def fmt(x):
    return f"{float(x):.9g}" if isinstance(x, Decimal) else str(x)


def main():
    assert __debug__
    print("SOURCE", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for arm, tau, q in product(ARMS, TAU, Q):
        a = run((Decimal(1), tau, q), arm)
        assert a["err"] < EPS and not a["reject"] and not a["up"]
    print("equilibrium 64 OK")
    grid = list(product(SIGMA, TAU, Q))
    data = {a: [run(k, a) for k in grid] for a in ARMS}
    print("n", len(grid), "budget", BUDGET)
    for arm, rows in data.items():
        print("ARM", arm)
        for k in [
            "calls",
            "accepted",
            "reject",
            "up",
            "domain",
            "eq49",
            "total_up",
            "changed",
            "relapse",
        ]:
            print(k, sum(r[k] for r in rows))
        for k in ["kkt", "original", "gap"]:
            print("max", k, fmt(max(r[k] for r in rows)))
        for k in ("err", "kl"):
            print("median", k, fmt(median(r[k] for r in rows)))
        hits = [r["first"] for r in rows if r["first"]]
        print(
            "hit_n",
            len(hits),
            "median_calls_hits",
            median(hits) if hits else "-",
            "below_final",
            sum(r["err"] < GOAL for r in rows),
        )
        a = rows[grid.index(EXAMPLE)]
        print(
            "EXAMPLE",
            arm,
            "err first relapse reject kl",
            *(fmt(a[k]) for k in ("err", "first", "relapse", "reject", "kl")),
        )
        if a["event"]:
            print("up_example call dKL dK dH gap", *map(fmt, a["event"]))
    for left, right in ("RJ", "RA", "RT", "AJ", "AT"):
        pairs = list(zip(data[left], data[right], strict=True))
        diffs = [a["err"] - b["err"] for a, b in pairs]
        print(
            left + "-" + right,
            "median",
            fmt(median(diffs)),
            "wins ties losses",
            sum(x < 0 for x in diffs),
            sum(x == 0 for x in diffs),
            sum(x > 0 for x in diffs),
            "below_delta",
            sum(int(a["err"] < GOAL) - int(b["err"] < GOAL) for a, b in pairs),
        )
    print("sigma0 tau q W2_J W2_A W2_R W2_T rejects_R KL_up_A")
    for i, key in enumerate(grid):
        print(
            *key,
            *(fmt(data[a][i]["err"]) for a in ARMS),
            data["R"][i]["reject"],
            data["A"][i]["up"],
        )
    print("END OK")


if __name__ == "__main__":
    main()
