"""Small-dimension checks for the binary row-addition walk on GL(n,2), n = 3, 4.

For n = 3 and n = 4 this script
  (a) enumerates GL(n,2) and checks the relation (AB)^2 = C, ABABC = I for every
      ordered triple of distinct indices, with A = I+E_ij, B = I+E_jk, C = I+E_ik;
  (b) computes the second largest and the smallest eigenvalue of the transition
      operator P on functions on GL(n,2) (dense for n = 3, Lanczos for n = 4);
  (c) computes, with exact integer path counts, the total variation distance
      from the identity at each time and reports the first time at which it is
      at most 1/2, 1/4, 1/10, 1/100.
Output: data/gl_small.txt.  Usage: python3 code/gl_small.py
"""
import itertools, sys
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def matmul2(a, b, n):
    # matrices as tuples of row bitmasks; row i of a*b = xor of rows j of b with a[i] bit j set
    return tuple(_comb(r, b, n) for r in a)


def _comb(r, b, n):
    s = 0
    for j in range(n):
        if (r >> j) & 1:
            s ^= b[j]
    return s


def elem(i, j, n):
    # I + E_ij : adds row j to row i under left multiplication
    rows = [1 << m for m in range(n)]
    rows[i] ^= 1 << j
    return tuple(rows)


def rank2(rows):
    rows = list(rows); r = 0
    for bit in range(len(rows)):
        piv = next((m for m in range(r, len(rows)) if (rows[m] >> bit) & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for m in range(len(rows)):
            if m != r and (rows[m] >> bit) & 1:
                rows[m] ^= rows[r]
        r += 1
    return r


def run(n, out):
    I = tuple(1 << m for m in range(n))
    # (a) relation check
    bad = 0
    for i, j, k in itertools.permutations(range(n), 3):
        A, B, C = elem(i, j, n), elem(j, k, n), elem(i, k, n)
        AB = matmul2(A, B, n)
        ABAB = matmul2(AB, AB, n)
        if ABAB != C or matmul2(ABAB, C, n) != I:
            bad += 1
    out.append(f"n={n}: ordered triples checked {n*(n-1)*(n-2)}, failures of ABAB=C and ABABC=I: {bad}")
    # enumerate group
    elems = [m for m in itertools.product(range(2 ** n), repeat=n) if rank2(m) == n]
    index = {m: t for t, m in enumerate(elems)}
    N = len(elems)
    gens = [(a, b) for a in range(n) for b in range(n) if a != b]
    nbr = np.empty((N, len(gens)), dtype=np.int64)
    for t, m in enumerate(elems):
        for g, (a, b) in enumerate(gens):
            rows = list(m); rows[b] ^= rows[a]
            nbr[t, g] = index[tuple(rows)]
    deg = len(gens)
    P = csr_matrix((np.full(N * deg, 1.0 / deg), nbr.ravel(), np.arange(0, N * deg + 1, deg)), shape=(N, N))
    P.sum_duplicates()
    assert abs(P - P.T).max() < 1e-15
    if N <= 200:
        ev = np.linalg.eigvalsh(P.toarray())
        second, smallest = ev[-2], ev[0]
    else:
        top = eigsh(P, k=3, which='LA', tol=1e-12)[0]
        second = sorted(top)[-2]
        smallest = eigsh(P, k=1, which='SA', tol=1e-12)[0][0]
    out.append(f"n={n}: |GL(n,2)|={N}, second largest eigenvalue {second:.12f}, smallest eigenvalue {smallest:.12f} (>= -23/25 = -0.92: {smallest >= -0.92})")
    # (c) exact TV from the identity with integer path counts
    counts = np.zeros(N, dtype=object); counts[index[I]] = 1
    thresholds = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 10), Fraction(1, 100)]
    first = {}
    t = 0
    tv_list = []
    while len(first) < len(thresholds) and t < 200:
        total = deg ** t
        # 2 TV * total * N = sum | N c - total |
        s = sum(abs(N * c - total) for c in counts)
        tv = Fraction(s, 2 * total * N)
        tv_list.append(tv)
        for th in thresholds:
            if th not in first and tv <= th:
                first[th] = t
        # pull formulation: new[x] = sum_g counts[g x]; generators are involutions so this equals push
        new = sum(counts[nbr[:, g]] for g in range(deg))
        counts = new
        t += 1
    out.append(f"n={n}: first time with d_TV <= 1/2, 1/4, 1/10, 1/100 from the identity: " + ", ".join(str(first[th]) for th in thresholds))
    out.append(f"n={n}: d_TV(t) for t=0..{len(tv_list)-1}: " + " ".join(f"{float(x):.6f}" for x in tv_list))


if __name__ == "__main__":
    out = []
    for n in (3, 4):
        run(n, out)
    text = "\n".join(out)
    print(text)
    with open(sys.argv[1] if len(sys.argv) > 1 else "data/gl_small.txt", "w") as fh:
        fh.write(text + "\n")
