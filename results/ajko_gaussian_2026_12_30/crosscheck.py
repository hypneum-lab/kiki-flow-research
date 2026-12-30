"""Independent replay of the same G1 grid with a bracketed root, 65 digits."""

import hashlib
from collections import Counter
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 65
tol = Decimal("1e-32")
print("VERIFY", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
table = Path("output.txt").read_text().split("rejects_R KL_up_A\n")[1].split("END OK")[0]
GRID_SIZE = 80
assert __debug__ and len(table.splitlines()) == GRID_SIZE
seen = set()
checks = Counter()
for line in table.splitlines():
    a, t, q, *expect = map(Decimal, line.split())
    assert (a, t, q) not in seen
    seen.add((a, t, q))
    for j, mode in enumerate("JART"):
        h = t if mode == "T" else q * t * t
        x, old, reject, up, fallback = a, a, 0, 0, False
        for calls in range(1, 51):
            u = (x - old) / t if mode in "AR" and not fallback else Decimal(0)
            center = x + q * t * u
            if center <= 0:
                print("STOP", mode, a, t, q, calls, center)
                assert expect[j].is_infinite()
                checks["stop"] += 1
                break
            lo, hi = Decimal(0), center + 2
            for _ in range(175):
                z = (lo + hi) / 2
                if (1 + h) * z * z > center * z + h:
                    hi = z
                else:
                    lo = z
            assert abs(z - center + h * (z - 1 / z)) < Decimal("1e-46")
            change = (z - x) * (z + x) / 2 - (z / x).ln()
            w = (z - x) / t
            if mode in "AR":
                damp = (1 / q - 1) * w * w / 2
                gap = change + (w * w - u * u) / 2 + damp + (w - u) ** 2 / 2
                bregman = (x - z) ** 2 / 2 + x / z - 1 - (x / z).ln()
                assert abs(gap + bregman + damp) < Decimal("1e-46")
                assert gap <= tol
                checks[mode + "_eq"] += 1
            if mode == "R" and change > tol:
                assert not fallback
                fallback = True
                reject += 1
                continue
            fallback = False
            up += int(change > tol)
            old, x = x, z
        else:
            assert abs(abs(x - 1) - expect[j]) <= max(Decimal("1e-40"), Decimal("6e-9") * expect[j])
        if mode == "A":
            assert up == expect[5]
        if mode == "R":
            assert reject == expect[4] and up == 0
        checks[mode + "_up"] += up
        checks[mode + "_reject"] += reject
print("unique", len(seen), dict(checks))
print("INDEPENDENT_CHECK_OK")
