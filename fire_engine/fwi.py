"""Canadian Fire Weather Index (Van Wagner 1987), vectorised over weather points.
Inputs per day: noon temperature (C), relative humidity (%), wind (km/h), 24h rain (mm).
Day-length adjustments use the standard 46N tables (no latitude correction): good enough for a
relative index in a student prototype, say so in the report."""
import numpy as np

_LE = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])   # DMC day length
_LF = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])  # DC day length


def _ffmc(T, H, W, r, F0):
    mo = 147.2 * (101 - F0) / (59.5 + F0)
    rf = np.maximum(r - 0.5, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        wet = 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / np.where(rf > 0, rf, 1)))
    wet = wet + np.where(mo > 150, 0.0015 * (mo - 150) ** 2 * np.sqrt(rf), 0)
    mo = np.where(rf > 0, np.minimum(mo + wet, 250), mo)
    Ed = 0.942 * H ** 0.679 + 11 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    Ew = 0.618 * H ** 0.753 + 10 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    ko = 0.424 * (1 - (H / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - (H / 100) ** 8)
    kd = ko * 0.581 * np.exp(0.0365 * T)
    k1 = 0.424 * (1 - ((100 - H) / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - ((100 - H) / 100) ** 8)
    kw = k1 * 0.581 * np.exp(0.0365 * T)
    m = np.where(mo > Ed, Ed + (mo - Ed) * 10 ** (-kd),
                 np.where(mo < Ew, Ew - (Ew - mo) * 10 ** (-kw), mo))
    return 59.5 * (250 - m) / (147.2 + m)


def _dmc(T, H, r, P0, month):
    Le = _LE[month - 1]
    re = np.where(r > 1.5, 0.92 * r - 1.27, 0.0)
    mo = 20 + np.exp(5.6348 - P0 / 43.43)
    b = np.where(P0 <= 33, 100 / (0.5 + 0.3 * P0),
                 np.where(P0 <= 65, 14 - 1.3 * np.log(np.maximum(P0, 1e-6)),
                          6.2 * np.log(np.maximum(P0, 1e-6)) - 17.2))
    Mr = mo + 1000 * re / (48.77 + b * re)
    Pr = np.maximum(244.72 - 43.43 * np.log(np.maximum(Mr - 20, 1e-6)), 0)
    P0 = np.where(r > 1.5, Pr, P0)
    K = 1.894 * (np.maximum(T, -1.1) + 1.1) * (100 - H) * Le * 1e-6
    return P0 + 100 * K


def _dc(T, r, D0, month):
    rd = np.where(r > 2.8, 0.83 * r - 1.27, 0.0)
    Qo = 800 * np.exp(-D0 / 400)
    Dr = 400 * np.log(800 / (Qo + 3.937 * rd))
    D0 = np.where(r > 2.8, np.maximum(Dr, 0), D0)
    V = np.maximum(0.36 * (np.maximum(T, -2.8) + 2.8) + _LF[month - 1], 0)
    return D0 + 0.5 * V


def fwi_series(months, T, H, W, R):
    """months: (days,) ints 1..12. T,H,W,R: (days, npts). Returns FWI (days, npts)."""
    days, npts = T.shape
    F, P, D = np.full(npts, 85.0), np.full(npts, 6.0), np.full(npts, 15.0)
    H = np.clip(H, 1, 100)
    out = np.zeros_like(T, dtype="float32")
    for i in range(days):
        t, h, w, r = T[i], H[i], np.maximum(W[i], 0), np.maximum(R[i], 0)
        F = _ffmc(t, h, w, r, F)
        P = _dmc(t, h, r, P, int(months[i]))
        D = _dc(t, r, D, int(months[i]))
        m = 147.2 * (101 - F) / (59.5 + F)
        isi = 0.208 * np.exp(0.05039 * w) * 91.9 * np.exp(-0.1386 * m) * (1 + m ** 5.31 / 4.93e7)
        bui = np.where(P <= 0.4 * D, 0.8 * P * D / np.maximum(P + 0.4 * D, 1e-6),
                       P - (1 - 0.8 * D / np.maximum(P + 0.4 * D, 1e-6)) * (0.92 + (0.0114 * P) ** 1.7))
        bui = np.maximum(bui, 0)
        fD = np.where(bui <= 80, 0.626 * bui ** 0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))
        B = 0.1 * isi * fD
        with np.errstate(invalid="ignore"):
            out[i] = np.where(B > 1, np.exp(2.72 * (0.434 * np.log(np.maximum(B, 1e-9))) ** 0.647), B)
    return out
