"""Separate the menu's default from today's orders. Python standard library."""
import csv
import random
import sys

SEEDS = range(30)
MODES = ("fixed", "fixed_cache", "last", "daily", "gate2", "gate3", "gate4", "last5", "no_cache")
LIMIT = 14


def stream(seed, block):
    # Independent streams keep permanent changes and token noise paired.
    duration = random.Random(3 * seed)
    temporary = random.Random(3 * seed + 1)
    noise = random.Random(3 * seed + 2)
    day = 0
    for period in range(20):
        default = period % 2
        for _ in range(duration.randint(64, 136)):
            if day % block == 0:
                other = temporary.random() < 0.10
            local = default ^ other
            orders = tuple(local ^ (noise.random() < 0.10) for _ in range(9))
            yield default, local, orders
            day += 1


class Reader:
    def __init__(self, mode):
        self.mode = mode
        self.stable = 0  # Everyone knows the initial default.
        self.run = 0
        self.window = 0
        self.k = int(mode[-1]) if mode.startswith("gate") else 3

    def observe_day(self, orders):
        votes = hits = 0
        for order in orders:
            if self.mode in ("fixed", "last", "no_cache") or votes == 0:
                prediction = self.stable
            else:
                prediction = int(votes > 0)
            hits += prediction == order
            votes += 2 * order - 1
            if self.mode == "last":
                self.stable = order

        majority = int(votes > 0)
        if self.mode == "daily":
            self.stable = majority
        elif self.mode == "last5":
            self.window = (2 * self.window + majority) & 31
            self.stable = int(self.window.bit_count() >= 3)
        elif self.mode.startswith("gate") or self.mode == "no_cache":
            self.run = self.run + 1 if majority != self.stable else 0
            if self.run == self.k:
                self.stable ^= 1
                self.run = 0
        return hits


def measure(days, mode):
    reader = Reader(mode)
    hits = right = today = damage = delay = misses = shifts = 0
    prev = 0
    age = None
    for default, local, orders in days:
        start = reader.stable
        hits += reader.observe_day(orders)
        correct = reader.stable == default
        right += correct
        today += reader.stable == local
        damage += start == default and not correct
        if default != prev:
            assert age is None
            shifts += 1
            age = 0
        if age is not None:
            age += 1
            if correct or age == LIMIT:
                delay += age
                misses += not correct
                age = None
        prev = default
    assert age is None and shifts == 19
    return (len(days), 9 * len(days), hits, right, today, damage, shifts, delay, misses)


def check():
    r = Reader("gate3")
    # Before seeing any order we expect 0. Within a day we adapt immediately.
    assert r.observe_day([1] * 9) == 8 and r.stable == 0
    assert r.observe_day([0] * 9) == 9 and r.run == 0
    for i in (1, 2, 3):
        assert r.observe_day([1] * 9) == 8 and r.stable == (i == 3)
    assert r.observe_day([1] * 9) == 9
    # Changing the burst length must preserve the menu and independent noise.
    for a, b in zip(stream(0, 1), stream(0, 8)):
        assert a[0] == b[0]
        assert [x ^ a[1] for x in a[2]] == [x ^ b[1] for x in b[2]]


def summarize():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("block seed model days orders hits default_hits local_hits damage changes delay14 misses14".split())
    for block in (1, 8):
        totals = {method: [] for method in MODES}
        for seed in SEEDS:
            days = list(stream(seed, block))
            for method in MODES:
                row = measure(days, method)
                out.writerow((block, seed, method, *row))
                totals[method].append(row)
            assert totals["gate3"][-1][3:] == totals["no_cache"][-1][3:]
            assert totals["fixed"][-1][3:] == totals["fixed_cache"][-1][3:]
        print(f"block={block}    orders% default%   local% damage/1k  days  missed", file=sys.stderr)
        for mode, rows in totals.items():
            n, m, h, r, t, d, c, delay, misses = map(sum, zip(*rows))
            print(f"{mode:11} {100*h/m:7.2f} {100*r/n:8.2f} {100*t/n:8.2f}"
                  f" {1000*d/n:8.2f} {delay/c:6.2f} {misses:7d}", file=sys.stderr)


if __name__ == "__main__":
    check()
    summarize()
