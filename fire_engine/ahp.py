"""Analytic Hierarchy Process: weights from a pairwise matrix + consistency ratio."""
from fractions import Fraction
import numpy as np

RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def parse_matrix(rows):
    return np.array([[float(Fraction(str(v))) for v in r] for r in rows], dtype=float)


def ahp_weights(matrix):
    A = np.asarray(matrix, dtype=float)
    n = A.shape[0]
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    ci = (vals[k].real - n) / (n - 1) if n > 2 else 0.0
    cr = ci / RI[n] if RI.get(n, 0) > 0 else 0.0
    return w, float(cr)
