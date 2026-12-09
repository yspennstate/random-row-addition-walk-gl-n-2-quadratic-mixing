"""Smallest value of <f,Hf>/<f,f> on V_k for small (n,k), H = n(I-P).

F_k = full-rank binary n-by-k arrays (columns stored as bitmasks), with the
k-column projection of the row-addition walk.  W_{<k} is spanned by the
indicators of the values of X|_U for the hyperplanes U of F_2^k (pullbacks
from smaller subspaces are contained in these); V_k is its orthogonal
complement in the counting inner product.  The script reports
min{<f,Hf>/<f,f> : 0 != f in V_k} and compares it with k/3.
Output: data/vk_energy.tsv.  Usage: python3 code/vk_energy.py
"""
import itertools, sys
import numpy as np
from scipy.linalg import qr
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh


def frames(n, k):
    out = []
    for cols in itertools.product(range(1, 2 ** n), repeat=k):
        span = {0}
        ok = True
        for c in cols:
            if c in span:
                ok = False; break
            span |= {s ^ c for s in span}
        if ok:
            out.append(cols)
    return np.array(out, dtype=np.int64)


def generator(n, k, F):
    space = 2 ** n
    powers = space ** np.arange(k, dtype=np.int64)
    loc = {int(v): i for i, v in enumerate(F @ powers)}
    N = len(F); deg = n * (n - 1)
    nbr = np.empty((N, deg), dtype=np.int64); g = 0
    for a in range(n):
        for b in range(n):
            if a != b:
                nxt = F ^ (((F >> a) & 1) << b)
                keys = nxt @ powers
                nbr[:, g] = [loc[int(x)] for x in keys]; g += 1
    P = csr_matrix((np.full(N * deg, 1.0 / deg), nbr.ravel(), np.arange(0, N * deg + 1, deg)), shape=(N, N))
    P.sum_duplicates()
    return P


def lower_basis(n, k, F):
    N = len(F)
    if k == 1:
        return np.ones((N, 1)) / np.sqrt(N)
    cols = []
    for U in itertools.product((0, 1), repeat=k):
        if not any(U):
            continue
        # hyperplane = {alpha : <alpha,U> = 0}; take a basis of it
        hyper = [a for a in itertools.product((0, 1), repeat=k) if any(a) and sum(x * y for x, y in zip(a, U)) % 2 == 0]
        basis = []; span = {tuple([0] * k)}
        for a in hyper:
            if a not in span:
                basis.append(a); span |= {tuple((x + y) % 2 for x, y in zip(s, a)) for s in span}
        labels = []
        for a in basis:
            v = np.zeros(N, dtype=np.int64)
            for j in range(k):
                if a[j]:
                    v ^= F[:, j]
            labels.append(v)
        key = np.zeros(N, dtype=np.int64)
        for v in labels:
            key = key * (2 ** n) + v
        _, inv = np.unique(key, return_inverse=True)
        M = np.zeros((N, inv.max() + 1)); M[np.arange(N), inv] = 1.0
        cols.append(M)
    A = np.hstack(cols)
    Q, R, piv = qr(A, mode='economic', pivoting=True)
    d = np.abs(np.diag(R)); r = int((d > 1e-9 * d[0]).sum())
    return Q[:, :r]


def min_energy(n, k):
    F = frames(n, k)
    P = generator(n, k, F)
    N = len(F)
    Q = lower_basis(n, k, F)
    big = 10.0 * n
    def mv(v):
        v = np.asarray(v).ravel()
        w = v - Q @ (Q.T @ v)
        Hw = n * (w - P @ w)
        Hw = Hw - Q @ (Q.T @ Hw)
        return Hw + big * (Q @ (Q.T @ v))
    op = LinearOperator((N, N), matvec=mv, dtype=float)
    val, vec = eigsh(op, k=1, which='SA', tol=1e-10, maxiter=20000)
    v = vec[:, 0]
    resid = np.linalg.norm(mv(v) - val[0] * v)
    leak = np.linalg.norm(Q.T @ v)
    return N, Q.shape[1], val[0], resid, leak


if __name__ == "__main__":
    cases = [(n, 1) for n in range(3, 13)] + [(n, 2) for n in range(3, 9)] + [(4, 3)]
    lines = ["n\tk\tframes\tdim_W_lower\tmin_energy_on_V_k\tk_over_3\tresidual\tW_lower_component"]
    for n, k in cases:
        N, w, e, res, leak = min_energy(n, k)
        lines.append(f"{n}\t{k}\t{N}\t{w}\t{e:.10f}\t{k/3:.4f}\t{res:.1e}\t{leak:.1e}")
        print(lines[-1], flush=True)
    with open(sys.argv[1] if len(sys.argv) > 1 else "data/vk_energy.tsv", "w") as fh:
        fh.write("\n".join(lines) + "\n")
