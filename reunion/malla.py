"""La foto como MALLA. Solo numpy y scipy: ni red ni datos, para poder probarla sola.
redes(): una o varias rejillas en la misma foto (particula y soporte). tela(): tension de cada atomo. relaja(): resortes XPBD con la foto como ancla.
fuga(): particulas con fuerzas. relieve(): brillo de cada columna frente al de sus vecinas."""
import numpy as np
from scipy.spatial import cKDTree
cross = lambda a, b: a[0] * b[1] - a[1] * b[0]


def base2(p):
    """Dos vectores de red: los dos grupos mas repetidos, y no paralelos, de flechas entre vecinos. Tercero: la diagonal corta."""
    if len(p) < 8: return None
    d, i = cKDTree(p).query(p, 7); nn = np.median(d[:, 1]); D = (p[i[:, 1:]] - p[:, None]).reshape(-1, 2); D = D[np.hypot(*D.T) < 1.6 * nn]
    if len(D) < 8: return None
    D = np.where((D[:, :1] < 0) | ((D[:, :1] == 0) & (D[:, 1:] < 0)), -D, D); t = cKDTree(D); B = t.query_ball_point(D, .18 * nn); c = np.array([len(q) for q in B]); o = []
    for j in np.argsort(-c):
        v = np.median(D[B[j]], 0)
        if c[j] >= 4 and all(abs(cross(v, w)) > .5 * np.hypot(*v) * np.hypot(*w) for w in o): o.append(v)
        if len(o) == 2: a, b = o; e = min((a + b, a - b), key=lambda z: np.hypot(*z)); return np.array([a, b, e])
    return None


def enlaces(p, G, tol=.3):
    """Aristas i -> j con j cerca de i + v. Devuelve i, j, tipo de flecha."""
    L = np.hypot(*G[:2].T).mean(); t = cKDTree(p); I, J, S = [], [], []
    for s, v in enumerate(G): d, j = t.query(p + v); k = np.where((d < tol * L) & (j != np.arange(len(p))))[0]; I.append(k); J.append(j[k]); S.append(np.full(len(k), s))
    return np.concatenate(I), np.concatenate(J), np.concatenate(S), L


def redes(p, nmax=3):
    """Busca una rejilla, aparta los atomos que le pertenecen (3 enlaces o mas) y repite con los que sobran."""
    libre = np.ones(len(p), bool); R = []
    for _ in range(nmax):
        G = base2(p[libre])
        if G is None: break
        i, j, _, _ = enlaces(p[libre], G); g = np.bincount(np.r_[i, j], minlength=libre.sum()); m = g >= 3
        if m.sum() < 6: break
        R.append(G); libre[np.where(libre)[0][m]] = False
    return R


def flechas(p, i, j, s, L, G, quien=None, r=3.5):
    """Flecha en reposo de cada arista: mediana de las aristas paralelas cercanas, SIN contar las que tocan a sus propios extremos."""
    V = p[j] - p[i]; M = (p[i] + p[j]) / 2; out = np.empty_like(V); n = np.zeros(len(V), int)
    for e in range(len(V)):
        u, w = (i[e], j[e]) if quien is None else (quien[e], quien[e]); k = (s == s[e]) & (i != u) & (j != u) & (i != w) & (j != w); c = k & (np.hypot(*(M - M[e]).T) < r * L)
        c = c if c.sum() >= 3 else k; n[e] = c.sum(); out[e] = np.median(V[c], 0) if c.any() else G[s[e]]
    return out, n


def tela(p, R=None):
    """Por atomo: tension (distancia a donde lo ponen sus vecinos, en pasos de red), apoyo (n. de vecinos que opinan, 0 a 6), red a la que pertenece y choque (distancia al mas cercano, en pasos)."""
    n = len(p); T = np.full(n, np.nan); A = np.zeros(n, int); Q = np.full(n, -1); H = np.ones(n)
    if n < 3: return dict(tension=T, apoyo=A, red=Q, choque=H)
    d1 = cKDTree(p).query(p, 2)[0][:, 1]; H = d1 / np.median(d1)
    for l, G in enumerate(redes(p) if R is None else R):
        i, j, s, L = enlaces(p, G)
        if not len(i): continue
        vi, _ = flechas(p, i, j, s, L, G, i); vj, _ = flechas(p, i, j, s, L, G, j); K = np.r_[i, j]; E = np.r_[p[j] - vi, p[i] + vj]   # cada extremo recibe la opinion del otro
        for k in np.unique(K): e = E[K == k]; t = np.hypot(*(p[k] - np.median(e, 0))) / L; best = len(e) > A[k] or (len(e) == A[k] and t < T[k]); (T.__setitem__(k, t), A.__setitem__(k, len(e)), Q.__setitem__(k, l)) if best else None
    return dict(tension=T, apoyo=A, red=Q, choque=H)


def aristas(p):
    """Resortes de toda la foto: cada atomo solo se une a los de su propia red, asi particula y soporte no se tiran entre si."""
    R = redes(p); Q = tela(p, R)["red"]; o = []
    for l, G in enumerate(R):
        i, j, s, L = enlaces(p, G)
        if not len(i): continue
        k = (Q[i] == l) & (Q[j] == l); i, j, s = i[k], j[k], s[k]
        if len(i): o.append((i, j, flechas(p, i, j, s, L, G)[0], np.full(len(i), L)))
    return [np.concatenate(z) for z in zip(*o)] if o else None


def relaja(p, E, k, rasga=np.inf, it=150):
    """XPBD. Ancla: el sitio de cada atomo en la foto, rigidez 1. Resortes: cada arista quiere medir su flecha en reposo, rigidez k. rasga: el resorte estirado mas de esa fraccion del paso se rompe, como tela que se desgarra."""
    if E is None or k == 0: return p.copy()
    i, j, v, L = E; ok = np.hypot(*(p[j] - p[i] - v).T) <= rasga * L; i, j, v = i[ok], j[ok], v[ok]
    if not len(i): return p.copy()
    x = p.copy(); lr = np.zeros_like(v); g = np.maximum(np.bincount(np.r_[i, j], minlength=len(p)), 1); w = 1 / np.maximum(g[i], g[j])[:, None]; al = 1 / k   # la foto es el estado previsto del paso: su inercia hace de ancla con rigidez 1
    for _ in range(it): dr = w * (-(x[j] - x[i] - v) - al * lr) / (2 + al); lr += dr; np.add.at(x, i, -dr); np.add.at(x, j, dr)
    return x


def fuga(p, pasos=80, dt=.02):
    """Suelta la simulacion sin ancla: choque fuerte de cerca, atraccion suave hasta 1,5 pasos. Devuelve fuerza inicial y cuanto viaja cada atomo (en pasos)."""
    d = cKDTree(p).query(p, min(5, len(p)))[0][:, 1:]; L = np.median(d[:, 0]); r0 = np.median(d) / L; x = p / L; x0 = x.copy(); f0 = None
    for _ in range(pasos):
        D = x[:, None] - x[None]; r = np.hypot(D[..., 0], D[..., 1]) + np.eye(len(p)) * 9; q = np.clip(r0 / np.maximum(r, .25), 0, 4); F = np.where(r < 1.6 * r0, 12 * (q ** 8 - q ** 4), 0) / r; f = (F[..., None] * D).sum(1); f0 = np.hypot(*f.T) if f0 is None else f0; s = dt * f; m = np.hypot(*s.T); x = x + s * np.minimum(1, .05 / np.maximum(m, 1e-9))[:, None]
    return np.log1p(f0), np.hypot(*(x - x0).T)


def relieve(p, h, K=8):
    """Cada columna es una altura h. Ajusta un plano inclinado a sus K vecinas (sin ella) y mide cuanto rompe el relieve, en desviaciones de esa foto. Negativo: mas baja de lo que toca."""
    n = len(p); o = np.zeros(n)
    if n < K + 2: return o
    _, i = cKDTree(p).query(p, K + 1)
    for k in range(n):
        q = i[k, 1:]; A = np.c_[p[q] - p[k], np.ones(K)]; w = np.ones(K)
        for _ in range(4): c = np.linalg.lstsq(A * w[:, None], h[q] * w, rcond=None)[0]; r = np.abs(h[q] - A @ c); w = 1 / np.sqrt(np.maximum(r, .1 * np.median(r) + 1e-9))
        o[k] = h[k] - c[2]
    return o / max(1.4826 * np.median(np.abs(o - np.median(o))), 1e-9)


if __name__ == "__main__":   # cristal de juguete: dos redes giradas, ruido, un atomo falso, uno movido; y XPBD frente a la solucion exacta
    g = np.random.default_rng(0); u, v = np.mgrid[-7:8, -7:8].reshape(2, -1); hexa = np.c_[u + .5 * v, v * .866] * 10; c, s = np.cos(.35), np.sin(.35); q = hexa @ [[c, s], [-s, c]]; a = hexa[(hexa[:, 0] < -4) & (np.abs(hexa) < 60).all(1)]; b = q[(q[:, 0] > 4) & (np.abs(q) < 60).all(1)]; t = np.vstack([a, b]); e = .4 * g.standard_normal(t.shape); p = t + e; i0 = int(np.hypot(*(t - [-30, 0]).T).argmin()); p[i0] += [1.5, 0]; p = np.vstack([p, [[-25, 14]]])
    print("redes", len(redes(p)), [np.round(G, 1).tolist() for G in redes(p)]); T = tela(p); print("tension mediana", np.nanmedian(T["tension"]).round(3), "movido", T["tension"][i0].round(3), "falso", T["tension"][-1], T["apoyo"][-1], "por red", np.bincount(T["red"] + 1)); E = aristas(p)
    for k in (.2, 1., 5.):
        i, j, w, L = E; n = len(p); A = np.eye(n); B = p.copy()
        for x, y, z in zip(i, j, w): A[x, x] += k; A[y, y] += k; A[x, y] -= k; A[y, x] -= k; B[x] -= k * z; B[y] += k * z
        x = np.linalg.solve(A, B); y = relaja(p, E, k); m = np.arange(n - 1) != i0; er = lambda z: np.hypot(*(z[:-1] - t)[m].T).mean(); print("k", k, "XPBD - exacta", np.abs(x - y).max().round(4), "error", er(p).round(3), "->", er(y).round(3), "movido tiron", round(1 - (y[i0] - t[i0])[0] / 1.5, 2), "rasgando", round(1 - (relaja(p, E, k, .12)[i0] - t[i0])[0] / 1.5, 2), er(relaja(p, E, k, .12)).round(3))
    f, dd = fuga(p); print("fuga: falso", dd[-1].round(2), f[-1].round(1), "mediana", np.median(dd).round(2), np.median(f).round(1)); h = 5 + .03 * p[:, 0] + .1 * g.standard_normal(len(p)); h[7] -= 2; print("relieve", relieve(p, h)[7].round(1))
