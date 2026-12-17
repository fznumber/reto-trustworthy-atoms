"""Un solo banco de pruebas para todos. Buscador y evaluador OFICIALES, umbral 0,25, solo validacion.

banco.evaluar(mi_metodo, "mi idea")      # mi_metodo: imagen -> imagen limpia (o mapa de atomos) del mismo tamano
banco.tabla()

Son 24 escenas de validacion que ninguna red uso para entrenar. El banco completo corre en AWS (96 escenas, series reales y BiFeO3).
"""
import zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import localization_metrics, pooled

AQUI = Path(__file__).parent; CSV = AQUI / "resultados" / "mis_resultados.csv"; _d = None
CONDICIONES = [(p, f) for p in (60, 15, 5) for f in (0., .4)]      # dosis y fondo
def datos():
    global _d
    if _d is None: z = np.load(AQUI / "datos" / "validacion.npz"); _d = [(str(e), int(n), x.astype(float), q[q[:, 0] > -50]) for e, n, x, q in zip(z["escena"], z["nivel"], z["x"], z["q"])]
    return _d
def ruido(im, dosis, fondo, b, rng):
    """Conteo de electrones con rastro horizontal, como en las fotos reales."""
    s = np.clip(im, 0, None) + fondo; return s + lfilter([1.], [1., -b], rng.poisson(s * dosis) - s * dosis, axis=1) / dosis
def _rng(*k): return np.random.default_rng(zlib.crc32(repr(k).encode()))
def _limpia(x): a, b = np.percentile(x, [1, 99]); return (x - a) / max(b - a, 1e-9)
def _hueco(im, xy, rng):
    d = cKDTree(xy).query(xy, 5)[0]; nn = d[:, 1]; g = np.where((d[:, 4] < 1.6 * nn) & (xy > 14).all(1) & (xy < 113).all(1) & (nn > 6))[0]
    if not len(g): return None
    i = int(rng.choice(g)); yy, xx = np.indices(im.shape); r = np.hypot(xx - xy[i, 0], yy - xy[i, 1]); R = nn[i] * .55; bg = np.percentile(im[(r > R - 1) & (r < R + 1)], 25); return im - np.maximum((im - bg) * np.clip((R - r) / 1.5 + .5, 0, 1), 0), xy[i]
def evaluar(metodo, nombre, rapido=True, guardar=True):
    """metodo="gaussiano" o "cruda" son las referencias oficiales. rapido=True usa 8 de las 24 escenas; un numero usa esa cantidad."""
    busca = {"gaussiano": lambda x: predict(x, sigma=1)["xy"], "cruda": lambda x: predict(x)["xy"]}.get(metodo) if isinstance(metodo, str) else (lambda x: predict(metodo(x))["xy"])
    E = sorted({d[0] for d in datos()}); E = E[::3] if rapido is True else E[:: max(1, len(E) // rapido)][:rapido] if rapido else E; S = [d for d in datos() if d[0] in E]; reto = [localization_metrics(busca(x), q) for _, _, x, q in S]; real, huecos = [], []
    for e, n, x, q in S:
        if n: continue
        im = _limpia(x)
        for c in CONDICIONES: g = _rng(e, c); real.append(localization_metrics(busca(ruido(im, *c, g.uniform(.3, .55), g)), q))
        for p in (60, 15, 5):
            g = _rng(e, p, "hueco"); v = _hueco(im, q, g)
            if v: o = busca(ruido(v[0], p, .2, g.uniform(.3, .55), g)); huecos.append(len(o) > 0 and np.hypot(*(o - v[1]).T).min() <= 2)
    a, b = pooled(reto), pooled(real); r = dict(metodo=nombre, F1_reto=round(a["f1"], 3), error_reto_px=round(a["mean_error_px"] or np.nan, 3), F1_realista=round(b["f1"], 3), error_realista_px=round(b["mean_error_px"] or np.nan, 3), inventados=a["fp"] + b["fp"], perdidos=a["fn"] + b["fn"], huecos_rellenados_pct=round(100 * float(np.mean(huecos)), 1), escenas=len(E))
    if guardar: CSV.parent.mkdir(exist_ok=True); t = pd.concat([pd.read_csv(CSV) if CSV.exists() else None, pd.DataFrame([r])]).drop_duplicates(["metodo", "escenas"], keep="last"); t.to_csv(CSV, index=False)
    return r
def tabla(): return pd.read_csv(CSV).sort_values("F1_realista", ascending=False).reset_index(drop=True)
