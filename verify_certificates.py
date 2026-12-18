"""Exact finite certificates for the nonspectral self-similar tile.

Use Python 3 with assertions enabled. The only optional argument is --mutate.
The tests concern finite identities. The analysis is proved in the paper.
"""

import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import gcd

if not __debug__:
    raise SystemExit("Refusing to run with -O (assertions disabled).")


EXPECTED = {
    "SEED": {
        "factorizations": 3, "sites_each": 144, "fibers": 6, "kernel": 6,
        "F": 60, "E": 12, "crt_sites": 720, "dual_labels": 720,
    },
    "GAP": {
        "grid_masks": 144, "zero_masks": 105, "min_square": 144,
        "common_spectra": 0, "forbidden_triples": 0, "parity_solutions": 0,
    },
    "WINDOW": {
        "N": 1200, "k": (20, 100), "bins": 2000, "area": 120000,
        "R_residues": 1440000, "D_digits": 1440000, "D_residues": 12,
        "nodes": 120000, "selections": (60, 12),
        "box": Fraction(1258 * 1210, 1199**2), "width": Fraction(70, 1200),
        "pi_coefficient": Fraction(7, 2), "strict_bound": Fraction(11), "gap": 12,
    },
    "WEAK": {
        "numerator_at_zero": 12, "total_numerator": 144,
        "support_sizes": (81, 113), "sites": (720, 1440000),
        "convolution_numerator": 12,
    },
    "TRANSFER": {
        "cyclic_order": 4, "layers": 5, "stack_size": 10,
        "common_spectrum": (0, 2), "grid_modulus": 12, "lifted_size": 6,
        "recovered_bins": 3,
    },
}


def powers_of_zeta():
    """1, zeta, ..., zeta^11 in Z[X]/(X^4 - X^2 + 1)."""
    table = [(1, 0, 0, 0)]
    for _ in range(12):
        a, b, c, d = table[-1]
        table.append((-d, a, b + d, c))
    assert table[0] == table[12] and len(set(table[:12])) == 12
    return tuple(table[:12])


ROOTS = powers_of_zeta()
ZERO = (0, 0, 0, 0)


def mask12(exponents):
    coefficients = [0] * 4
    for k in exponents:
        for j, value in enumerate(ROOTS[k % 12]):
            coefficients[j] += value
    return tuple(coefficients)


def modulus_squared(coefficients):
    """Multiply by the complex conjugate, using zeta^(-j) for conjugation."""
    return tuple(
        sum(a * b * ROOTS[(i - j) % 12][k]
            for i, a in enumerate(coefficients)
            for j, b in enumerate(coefficients))
        for k in range(4)
    )


def crt(x, y, t):
    return (25 * x + 36 * t) % 60, y % 12


def dual(a, b):
    return 5 * a % 12, b % 12, 3 * a % 5


def check_seed(mutate):
    f = [0, 5, 0, 7, 9, 2, 10, 4, 7, 8, 10, 10]
    if mutate:
        f[1] = 6
    e0 = {(x, y) for y, x in enumerate(f)}
    b0 = {(x, 0) for x in range(12)}
    b1 = {(x, -x % 12) for x in range(12)}
    b2 = {((3 * c + 4 * a) % 12, (4 * a + 6 * b) % 12)
          for a, b, c in product(range(3), range(2), range(2))}
    shapes = (b0, b1, b2)
    assert len(e0) == 12
    for i, shape in enumerate(shapes):
        sums = Counter(((x + u) % 12, (y + v) % 12)
                       for x, y in e0 for u, v in shape)
        assert len(shape) == 12
        assert len(sums) == 144 and set(sums.values()) == {1}, (
            "E0 + B%d must cover each site exactly once" % i,
            "covered", len(sums), "maximum multiplicity", max(sums.values()))
    assert sorted((x + y) % 12 for x, y in e0) == list(range(12))

    kernel = {(x, y) for x, y in product(range(12), repeat=2)
              if (x % 4, y % 2, (x - y) % 3) == (0, 0, 0)}
    assert kernel == {(4 * a, (4 * a + 6 * b) % 12)
                      for a, b in product(range(3), range(2))}
    assert len(kernel) == 6
    fibers = defaultdict(set)
    for x, y in e0:
        fibers[y % 2, (x - y) % 3].add(x % 4)
    assert len(fibers) == 6
    for key, residues in fibers.items():
        assert residues in ({0, 2}, {1, 3})
        assert residues == ({1, 3} if key in ((0, 2), (1, 1)) else {0, 2})
        assert residues | {(r + 3) % 4 for r in residues} == set(range(4))

    layers = (b0, b2, b2, b1, b1)
    F = {crt(x, y, t) for t, shape in enumerate(layers) for x, y in shape}
    E = {crt(x, y, 0) for x, y in e0}
    assert (len(F), len(E)) == (60, 12) and (0, 0) in F & E
    cover = Counter(((x + u) % 60, (y + v) % 12)
                    for x, y in F for u, v in E)
    assert len(cover) == 720 and set(cover.values()) == {1}

    labels = {(a, b): dual(a, b) for a, b in product(range(60), range(12))}
    assert len(set(labels.values())) == 720
    for x, y, t in product(range(12), range(12), range(5)):
        r, s = crt(x, y, t)
        assert (r % 12, s, r % 5) == (x, y, t)
        # Equality of pairings after clearing denominator 60.
        for (a, b), (u, v, w) in labels.items():
            lhs = a * r + 5 * b * s
            rhs = 5 * (u * x + v * y) + 12 * w * t
            assert (lhs - rhs) % 60 == 0
    summary = {
        "factorizations": len(shapes), "sites_each": len(sums),
        "fibers": len(fibers), "kernel": len(kernel), "F": len(F),
        "E": len(E), "crt_sites": len(cover), "dual_labels": len(labels),
    }
    return summary, F, E, shapes


def check_gap(F, shapes):
    squares = Counter()
    for u, v in product(range(12), repeat=2):
        masks = [mask12(u * x + v * y for x, y in shape) for shape in shapes]
        assert (masks[0] == ZERO) == (u != 0)
        assert (masks[1] == ZERO) == (u != v)
        assert (masks[2] == ZERO) == (
            u % 4 == 2 or v % 2 == 1 or (u + v) % 3 != 0)
        W = tuple(p + 2 * q + 2 * r for p, q, r in zip(*masks))
        assert (W == ZERO) == all(m == ZERO for m in masks)
        # Inverse dual map on the slice with trivial last character.
        a = (5 * u) % 60
        assert a % 5 == 0 and 5 * a % 12 == u and dual(a, v) == (u, v, 0)
        assert W == mask12((a // 5) * x + v * y for x, y in F)
        square = modulus_squared(W)
        assert square[1:] == (0, 0, 0)
        if W == ZERO:
            assert square[0] == 0
        else:
            assert square[0] >= 144
        squares[square[0]] += 1
    assert squares == {0: 105, 144: 10, 288: 12, 576: 15, 1296: 1, 3600: 1}
    minimum = min(value for value in squares if value)
    assert minimum == 144

    # Exhaustive backtracking verification of Lemma 2.1: no 12-character set
    # containing (0, 0) has all nonzero differences in the 105 common zeros.
    common_zeros = {
        (u, v) for u, v in product(range(12), repeat=2)
        if u != 0 and u != v and (u % 4 == 2 or v % 2 == 1 or (u + v) % 3 != 0)
    }
    assert len(common_zeros) == squares[0] == 105
    pts = [(u, v) for u in range(12) for v in range(12)]
    idx_of = {p: i for i, p in enumerate(pts)}
    adj = [0] * 144
    for i, (u1, v1) in enumerate(pts):
        mask = 0
        for j, (u2, v2) in enumerate(pts):
            if ((u1 - u2) % 12, (v1 - v2) % 12) in common_zeros:
                mask |= 1 << j
        adj[i] = mask

    def has_clique(cand_mask, need):
        if need == 0:
            return True
        if cand_mask.bit_count() < need:
            return False
        m = cand_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            cand_mask ^= lsb
            if has_clique(cand_mask & adj[v], need - 1):
                return True
            if cand_mask.bit_count() < need:
                return False
        return False

    common_spectra = 1 if has_clique(adj[idx_of[(0, 0)]], 11) else 0
    assert common_spectra == 0

    triples = [(x, y, z) for x, y, z in product(range(4), repeat=3)
               if all((a - b) % 4 == 2 for a, b in ((x, y), (x, z), (y, z)))]
    parity = [(a, b) for a, b in product(range(4), repeat=2)
              if a + b == 3 and a + (3 - b) == 3]
    assert not triples and not parity
    return {
        "grid_masks": sum(squares.values()), "zero_masks": squares[0],
        "min_square": minimum, "common_spectra": common_spectra,
        "forbidden_triples": len(triples), "parity_solutions": len(parity),
    }


def pi_upper_bound():
    # Integral from 0 to 1 of x^4(1-x)^4/(1+x^2) is strictly positive.
    # Divide the numerator by 1+x^2. The remainder -4 integrates to -pi
    # after division, so integrating the polynomial gives an upper bound.
    quotient = (4, 0, -4, 0, 5, -4, 1)
    numerator = [-4] + [0] * 8
    for i, c in enumerate(quotient):
        numerator[i] += c
        numerator[i + 2] += c
    assert numerator == [0, 0, 0, 0, 1, -4, 6, -4, 1]
    bound = sum(Fraction(c, i + 1) for i, c in enumerate(quotient))
    assert bound == Fraction(22, 7)
    return bound


def check_window(F, E, minimum_square):
    N = 1200
    n1, n2 = 60, 12
    k1, k2 = N // n1, N // n2
    assert (k1, k2) == (20, 100)
    progression = {(n1 * i, n2 * j) for i, j in product(range(k1), range(k2))}
    assert len(progression) == k1 * k2 == 2000
    FN = {(x + u, y + v) for x, y in F for u, v in progression}
    assert len(FN) == len(F) * len(progression) == 120000
    assert all(0 <= x < N and 0 <= y < N for x, y in FN)
    nodes = {(x + N * y) % (N * N) for x, y in FN}
    assert len(nodes) == len(FN)
    assert len({(x % N, y % N) for x, y in E}) == 12
    assert all(0 <= x < n1 and 0 <= y < n2 for x, y in F | E)

    # R_N gives the periodic tiling. For D_N, check the left inverse on
    # every digit. This verifies injectivity without storing large pairs.
    seen = bytearray(N * N)
    low_digits = Counter()
    for x, y in FN:
        for u, v in E:
            residue = ((x + u) % N) * N + (y + v) % N
            assert seen[residue] == 0, ("repeated R residue", residue)
            seen[residue] = 1
            dx, dy = u + N * x, v + N * y
            qx, rx = divmod(dx, N)
            qy, ry = divmod(dy, N)
            assert (qx, qy, rx, ry) == (x, y, u, v)
            low_digits[rx, ry] += 1
    assert seen.count(1) == N * N == len(FN) * len(E) == 1440000
    assert set(low_digits) == E and set(low_digits.values()) == {len(FN)}
    assert sum(low_digits.values()) == N**2

    box = Fraction((N + n1 - 2) * (N + n2 - 2), (N - 1)**2)
    width = Fraction(n1 - 1 + n2 - 1, N)
    assert box == Fraction(1258 * 1210, 1199**2) < 2
    assert width == Fraction(70, N) < Fraction(1, 2)

    # Distinct b coordinates force a progression zero on the exact grid.
    # On a common b, the only integral error with absolute value < 1 is 0.
    for n, k in ((n1, k1), (n2, k2)):
        assert n * k == N
        assert {a * k + b for a in range(n) for b in range(k)} == set(range(N))
        assert all((b - c) % k != 0
                   for b, c in product(range(k), repeat=2) if b != c)
        for a, delta_b in product(range(1 - n, n), range(1 - k, k)):
            numerator = a * k + delta_b
            assert ((n * numerator) % N == 0) == (delta_b == 0)
    # At (1/N, 0) the first progression vanishes, while F lies in a semicircle.
    assert 0 < n1 < N and n1 * k1 == N and 2 * (n1 - 1) < N
    first, rem = divmod(len(FN), k1 * k2)
    assert rem == 0 and first == len(F) == 60
    last_labels = Counter(dual(a, 0)[2] for a in range(n1))
    assert last_labels == {z: 12 for z in range(5)}
    second, rem = divmod(first, len(last_labels))
    assert rem == 0 and second == 12

    cx, cy = Fraction(n1 - 1, 2), Fraction(n2 - 1, 2)
    radius = max(abs(x - cx) + abs(y - cy) for x, y in F)
    assert radius == cx + cy == 35
    coefficient = Fraction(2 * len(F) * radius, N)
    upper = coefficient * pi_upper_bound()
    assert coefficient == Fraction(7, 2)
    assert upper == 11 and upper < 12 and 12**2 == minimum_square
    summary = {
        "N": N, "k": (k1, k2), "bins": len(progression), "area": len(FN),
        "R_residues": seen.count(1), "D_digits": sum(low_digits.values()),
        "D_residues": len(low_digits), "nodes": len(nodes),
        "selections": (first, second), "box": box, "width": width,
        "pi_coefficient": coefficient, "strict_bound": upper, "gap": 12,
    }
    return summary, FN


def difference_counts(E, m, n):
    # The numerator of h is the autocorrelation of 1_E, so its Fourier
    # transform is the squared modulus of the Fourier transform of 1_E.
    h = Counter(((x - u) % m, (y - v) % n) for x, y in E for u, v in E)
    assert h[0, 0] == len(E) == 12 and sum(h.values()) == 144
    assert all(w > 0 and h[-x % m, -y % n] == w for (x, y), w in h.items())
    return h


def check_weak(F, E, FN, N):
    h = difference_counts(E, 60, 12)
    counts = Counter()
    for x, y in F:
        for (u, v), weight in h.items():
            counts[(x + u) % 60, (y + v) % 12] += weight
    assert len(counts) == 720 and set(counts.values()) == {12}
    assert all(h[(x - u) % 60, (y - v) % 12] == 0
               for x, y in F for u, v in F if (x, y) != (u, v))

    # Work in the full quotient as well. Each site receives weight 12.
    # At sites of F_N the diagonal alone contributes 12, excluding
    # any off-diagonal contribution there by nonnegativity.
    hN = difference_counts(E, N, N)
    full = bytearray(N * N)
    for x, y in FN:
        for (u, v), weight in hN.items():
            full[((x + u) % N) * N + (y + v) % N] += weight
    assert full.count(hN[0, 0]) == N**2
    assert all(full[x * N + y] == hN[0, 0] for x, y in FN)
    return {
        "numerator_at_zero": h[0, 0], "total_numerator": sum(h.values()),
        "support_sizes": (len(h), len(hN)),
        "sites": (len(counts), len(full)), "convolution_numerator": full[0],
    }


def check_transfer():
    """Two complements of {0,2} in Z_4 and their coprime extension."""
    order = 4
    S = (0, 2)
    patterns = ((0, 1), (0, 3))
    t = order
    layers = [C for j, C in enumerate(patterns) for _ in range(t**j)]
    ell = len(layers)
    assert ell == 5 and gcd(ell, order) == 1
    stack = {(x, i) for i, C in enumerate(layers) for x in C}
    cover = Counter(((x + s) % order, i) for x, i in stack for s in S)
    assert len(cover) == order * ell and set(cover.values()) == {1}

    common_zeros = set()
    for a in range(order):
        masks = [mask12(3 * a * x for x in C) for C in patterns]
        polynomial = tuple(u + t * v for u, v in zip(*masks))
        assert polynomial == mask12(3 * a * x for x, _ in stack)
        assert (polynomial == ZERO) == all(w == ZERO for w in masks)
        if polynomial == ZERO:
            common_zeros.add(a)
    assert common_zeros == {2}
    common = (0, 2)
    spectrum = set(product(common, range(ell)))
    assert len(spectrum) == len(stack)
    for a, b in spectrum:
        for c, d in spectrum:
            if a != c:
                assert (a - c) % order in common_zeros
                assert all(mask12(3 * (a - c) * x for x in C) == ZERO
                           for C in layers)
            elif b != d:
                # Constant layer size times a full nontrivial geometric sum.
                assert {len(C) for C in layers} == {2}
                assert {(b - d) * j % ell for j in range(ell)} == set(range(ell))

    # Test both directions of the grid argument on F={0,1}, N=12.
    N = 12
    k = N // order
    F = patterns[0]
    FN = {x + order * j for x in F for j in range(k)}
    assert sorted((x + s) % N for x in FN for s in S) == list(range(N))
    assert len({s + N * x for x in FN for s in S}) == N
    lifted = {a * k + b for a, b in product(common, range(k))}
    assert len(lifted) == len(FN) == 6
    for x, y in product(lifted, repeat=2):
        if x == y:
            continue
        assert mask12((x - y) * z for z in FN) == ZERO
        progression = mask12((x - y) * order * j for j in range(k))
        assert (progression == ZERO) == (x % k != y % k)
        if x % k == y % k:
            assert mask12((x - y) * z for z in F) == ZERO
    bins = defaultdict(list)
    for index in lifted:
        a, b = divmod(index, k)
        bins[b].append(a)
    assert len(bins) == k and all(tuple(sorted(A)) == common for A in bins.values())
    return {
        "cyclic_order": order, "layers": ell, "stack_size": len(stack),
        "common_spectrum": common, "grid_modulus": N,
        "lifted_size": len(lifted), "recovered_bins": len(bins),
    }


def main():
    if sys.argv[1:] not in ([], ["--mutate"]):
        print("Usage: python -B verify_certificates.py [--mutate]", file=sys.stderr)
        return 2
    results = {}
    results["SEED"], F, E, shapes = check_seed(mutate=bool(sys.argv[1:]))
    results["GAP"] = check_gap(F, shapes)
    results["WINDOW"], FN = check_window(F, E, results["GAP"]["min_square"])
    results["WEAK"] = check_weak(F, E, FN, results["WINDOW"]["N"])
    results["TRANSFER"] = check_transfer()
    assert results == EXPECTED, (results, EXPECTED)
    for name in EXPECTED:
        print(name, " ".join(f"{key}={val}" for key, val in results[name].items()))
    print("PASS", len(results), "exact finite certificate groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
