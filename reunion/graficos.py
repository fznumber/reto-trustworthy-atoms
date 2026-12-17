"""Figuras del notebook de la reunion. Cada funcion es una seccion: el notebook solo las llama."""
import html, json
from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from atoms_challenge.baseline import predict as buscador
from atoms_challenge.metrics import match_coordinates
from method.evidence import at, evidence_map, normalize
from method.pipeline import predict as con_confianza
import banco, malla, receta, redes

AQUI = Path(__file__).parent; VERDE, ROJO, AMBAR, AZUL, GRIS = "#1f9d61", "#e5484d", "#f5a524", "#2f7de1", "#9aa3af"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 90}); _m = {}
def _red(k):
    if k not in _m: _m[k] = redes.metodo(redes.cargar("restormer", {"limpiar": "m_restormer.pt", "localizar": "d_mapa_fis.pt"}[k]))
    return _m[k]
def limpiar(x): return _red("limpiar")(x)
def localizar(x): return _red("localizar")(x)
def cruce(x):
    """El modelo recomendado hoy: promedio de la foto limpia y del mapa de atomos."""
    return (normalize(limpiar(x)) + normalize(localizar(x))) / 2
def _im(a, x, t, **k): a.imshow(x, cmap=k.pop("cmap", "gray"), **k); a.set_title(t, fontsize=12); a.axis("off")
def _juicio(a, p, q):
    m, _ = match_coordinates(p, q); b, v = np.isin(np.arange(len(p)), m[:, 0]), np.isin(np.arange(len(q)), m[:, 1]); a.scatter(*p[b].T, s=38, facecolors="none", edgecolors="#35e06a", linewidths=1.3); a.scatter(*p[~b].T, s=60, c=ROJO, marker="x"); a.scatter(*q[~v].T, s=70, facecolors="none", edgecolors="#ffd43b", linewidths=1.6); return int(b.sum()), int((~b).sum()), int((~v).sum())


def el_reto(n=9):
    _, niv, x, q = banco.datos()[n]; f, e = plt.subplots(1, 3, figsize=(15, 5)); _im(e[0], x, f"1. La foto del microscopio (ruido {niv} de 11)"); _im(e[1], limpiar(x), "2. La foto limpia"); _im(e[2], x, f"3. La respuesta: {len(q)} átomos"); e[2].scatter(*q.T, s=34, facecolors="none", edgecolors="#ffd43b"); plt.tight_layout(); plt.show()
def modelo(n=9):
    """Foto -> limpia -> mapa de atomos -> resultado, comparado con la respuesta."""
    _, niv, x, q = banco.datos()[n]; f, e = plt.subplots(1, 4, figsize=(19, 5.2)); _im(e[0], x, f"Foto (ruido {niv} de 11)"); _im(e[1], limpiar(x), "Red 1: limpiar"); _im(e[2], localizar(x), "Red 2: localizar"); c = cruce(x); _im(e[3], c, ""); b, i, p = _juicio(e[3], buscador(c)["xy"], q); e[3].set_title(f"Cruce: {b} bien, {i} inventados, {p} perdidos", fontsize=12); plt.tight_layout(); plt.show()
def confianza(n=9):
    _, niv, x, q = banco.datos()[n]; r = con_confianza(x); f, e = plt.subplots(1, 2, figsize=(11, 5.4)); _im(e[0], x, f"Foto (ruido {niv} de 11)"); _im(e[1], r.cleaned, f"{r.green.sum()} confiables (verde), {(~r.green).sum()} por revisar (rojo)"); e[1].scatter(*r.xy[r.green].T, s=45, facecolors="none", edgecolors="#35e06a"); e[1].scatter(*r.xy[~r.green].T, s=60, c=ROJO, marker="x"); plt.tight_layout(); plt.show()


COL = dict(modelo="Modelo", que_es="Qué es", nota="Nota", reto="Reto", realista="Ruido real", err="Error px", bfo_ruido="BiFeO3 con ruido", huecos="Huecos rellenados %", huecos_real="Huecos en foto real %")
def leaderboard(todos=False, ordenar="nota"):
    """todos=True: los mas de 60 modelos. ordenar: nota, reto, realista, err, huecos o huecos_real."""
    t = pd.read_csv(AQUI / "resultados/leaderboard.csv"); t = t if todos else t[t.principal]; t = t.sort_values(ordenar, ascending=ordenar in ("err", "huecos", "huecos_real"), na_position="last")[[c for c in COL if todos or c != "que_es"]].rename(columns=COL).reset_index(drop=True); t.index += 1; alto, bajo = ["Nota", "Reto", "Ruido real", "BiFeO3 con ruido"], ["Error px", "Huecos rellenados %", "Huecos en foto real %"]
    return t.style.format({**{c: "{:.3f}" for c in alto}, "Error px": "{:.2f}", bajo[1]: "{:.0f}", bajo[2]: "{:.0f}"}, na_rep="—").highlight_max(subset=alto, props="color:#1f9d61;font-weight:700").highlight_min(subset=bajo, props="color:#1f9d61;font-weight:700").set_properties(subset=[c for c in ("Modelo", "Qué es") if c in t], **{"text-align": "left", "white-space": "normal", "min-width": "190px"}).set_properties(subset=["Modelo"], **{"font-weight": "600"})
NOM = dict(gauss_oficial=("Filtro gaussiano", GRIS), o_resunet=("ResUNet, receta básica", "#b07cd8"), autores_unet=("U-Net publicada", AMBAR), m_restormer=("Limpiar", AZUL), d_mapa=("Localizar", ROJO), x_limpia_mapa=("Cruce básico", VERDE))
def por_ruido():
    d = json.load(open(AQUI / "resultados/por_nivel.json")); f, e = plt.subplots(1, 2, figsize=(16, 5.2)); 
    for k, (n, c) in NOM.items():
        w = 3 if k == "x_limpia_mapa" else 1.8; e[0].plot(range(12), [d[k][f"escalera {i:02d}"][0] for i in range(12)], "o-", c=c, lw=w, ms=4, label=n)
        for o, b in ((0, "0.0"), (4, "0.4")): e[1].plot(np.arange(3) + o, [d[k][f"realista dosis{p}_fondo{b}"][0] for p in (60, 15, 5)], "o-", c=c, lw=w, ms=4)
    e[0].set(title="Imágenes del reto", xlabel="nivel de ruido", ylabel="F1 (1 es perfecto)", ylim=(.82, 1.005)); e[1].set(title="Ruido como el de las fotos reales", ylabel="F1", ylim=(.3, 1.03)); e[1].set_xticks([0, 1, 2, 4, 5, 6], ["muchos", "medio", "pocos"] * 2); e[1].set_xlabel("fondo oscuro                    electrones                    fondo brillante"); e[0].legend(fontsize=10, loc="lower left", frameon=False); plt.tight_layout(); plt.show()

def error_por_ruido():
    """F1 y error de posicion en cada nivel de ruido del reto."""
    d = json.load(open(AQUI / "resultados/por_nivel.json")); C = dict(cruda=("Foto cruda", "#8c6239"), gauss_oficial=NOM["gauss_oficial"], o_resunet=NOM["o_resunet"], autores_unet=NOM["autores_unet"], m_restormer=NOM["m_restormer"], d_mapa=NOM["d_mapa"], x_huecos=("Cruce con huecos", VERDE)); f, e = plt.subplots(1, 2, figsize=(16, 6))
    for j in (0, 1): [e[j].plot(range(12), [d[k][f"escalera {i:02d}"][j] for i in range(12)], "o-", c=c, lw=3 if k == "x_huecos" else 1.8, ms=5, label=n) for k, (n, c) in C.items()]; e[j].set_xticks(range(12)); e[j].set_xlabel("nivel de ruido"); e[j].grid(alpha=.25)
    e[0].set(title="¿Encuentra los átomos? F1, más alto es mejor", ylabel="F1"); e[1].set(title="¿Los ubica bien? Error de posición, más bajo es mejor", ylabel="error medio (píxeles)", ylim=(0, None)); e[0].legend(frameon=False, loc="lower left"); plt.tight_layout(); plt.show()


def _t(x): return torch.tensor(np.asarray(x), dtype=torch.float32, device=receta.dev)[None, None]
def loss_en_vivo(n=0):
    """Cambia una cosa de una foto casi limpia y mira que parte de la loss se queja."""
    D = [d for d in banco.datos() if d[1] == 0]; _, _, x, q = D[n]; x = normalize(x); d = cKDTree(q).query(q, 5)[0]; nn = d[:, 1]; br = at(nd.gaussian_filter(x, 1), q); g = np.where((d[:, 4] < 1.6 * nn) & (q > 20).all(1) & (q < 107).all(1) & (br > np.median(br)))[0]; i = int(g[len(g) // 2]); yy, xx = np.indices(x.shape); r = np.hypot(xx - q[i, 0], yy - q[i, 1]); R = nn[i] * .55; bg = np.percentile(x[(r > R - 1) & (r < R + 1)], 25); spot = np.maximum((x - bg) * np.clip((R - r) / 1.5 + .5, 0, 1), 0)
    T = cKDTree(q).query(np.c_[xx.ravel(), yy.ravel()])[0].reshape(x.shape); T[(xx < 15) | (yy < 15) | (xx > 112) | (yy > 112)] = 0; T[T > 12] = 0; h = np.unravel_index(T.argmax(), T.shape); inv = x + .8 * np.exp(-((xx - h[1]) ** 2 + (yy - h[0]) ** 2) / 8)
    V = {"perfecta": x, "perdió un átomo": x - spot, "inventó un átomo": inv, "corrió un átomo": x - spot + nd.shift(spot, (1.5, 1.5), order=1), "quedó borrosa": nd.gaussian_filter(x, 2)}; Q, ok = torch.tensor(q, dtype=torch.float32, device=receta.dev)[None], torch.ones(1, len(q), dtype=torch.bool, device=receta.dev); X = _t(x); F = []
    for k, v in V.items():
        y = _t(v)
        with torch.no_grad(): m, a, p = receta.atom_loss(y, Q, ok); lac = sum((receta.lacunarity_map(receta.onorm(y), s) - receta.lacunarity_map(receta.onorm(X), s)).abs().mean() for s in (3, 5, 9)) / 3; l1 = (receta.onorm(y) - receta.onorm(X)).abs().mean()
        F.append([float(l1), .03 * float(m), .03 * float(a), .015 * float(p), .1 * float(lac)])
    F = np.array(F) * 1000; F = np.maximum(F - F[0], 0)[1:]; N = ["L1:\nparecido", "átomos\nperdidos", "átomos\ninventados", "átomos\nmovidos", "lacunaridad"]; K = list(V)[1:]
    f = plt.figure(figsize=(17, 9)); G = f.add_gridspec(2, 10, height_ratios=[1, 1.05], hspace=.28)
    for j, (k, v) in enumerate(V.items()):
        a = f.add_subplot(G[0, 2 * j:2 * j + 2]); _im(a, v, k, vmin=0, vmax=1)
        if 0 < j < 4: a.scatter(*((h[1], h[0]) if j == 2 else q[i]), s=420, facecolors="none", edgecolors="#ffd43b", linewidths=2)
    a = f.add_subplot(G[1, 1:6]); a.imshow(F / np.maximum(F.max(0), 1e-9), cmap="Oranges", vmin=0, vmax=1.15, aspect="auto"); a.set_xticks(range(5), N, fontsize=11); a.set_yticks(range(4), K); a.tick_params(length=0); a.set_title("¿Qué parte se queja más en cada caso?", fontsize=13); [a.text(c, b, f"{F[b, c]:.1f}", ha="center", va="center") for b in range(4) for c in range(5)]; [z.set_visible(False) for z in a.spines.values()]
    a = f.add_subplot(G[1, 7:10]); y = np.arange(3); a.barh(y - .19, F[:3, 0], .36, color=GRIS, label="loss normal (solo L1)"); a.barh(y + .19, F[:3].sum(1), .36, color=VERDE, label="nuestra loss híbrida"); a.set_yticks(y, K[:3]); a.invert_yaxis(); a.set_title("Castigo por un solo átomo (x 1000)", fontsize=13); a.legend(frameon=False, loc="lower right"); plt.show()


def _lac(x, r=5, w=25): m = nd.uniform_filter(x, r); return nd.uniform_filter(m ** 2, w) / np.maximum(nd.uniform_filter(m, w) ** 2, 1e-4)
def dimension_fractal(x):
    """Conteo diferencial de cajas: la imagen como un relieve. Mas rugosa, numero mas alto."""
    x = np.clip(normalize(x), 0, 1) * 255; H = x.shape[0]; S = (2, 4, 8, 16); N = [sum(np.floor(b.max() / (s * 256 / H)) - np.floor(b.min() / (s * 256 / H)) + 1 for b in (x[i:i + s, j:j + s] for i in range(0, H - s + 1, s) for j in range(0, H - s + 1, s))) for s in S]; return np.polyfit(np.log([H / s for s in S]), np.log(N), 1)[0]
def textura(n=9):
    """Lacunaridad y dimension fractal en una foto, antes y despues de limpiar, y como se ve un atomo inventado."""
    _, niv, x, q = banco.datos()[n]; y = limpiar(x); lim = [d for d in banco.datos() if d[0] == banco.datos()[n][0] and d[1] == 0][0][2]; I = [(x, "ruidosa"), (y, "limpia"), (lim, "casi sin ruido (meta)")]; f, e = plt.subplots(2, 3, figsize=(15, 9.6))
    for j, (im, t) in enumerate(I): u = np.clip(normalize(im), 0, 1); _im(e[0, j], u, f"{t}\ndimensión fractal {dimension_fractal(im):.2f}"); _im(e[1, j], np.log(_lac(u)), "lacunaridad local", cmap="magma", vmin=0, vmax=1.6)
    plt.tight_layout(); plt.show()
    t = pd.read_csv(AQUI / "resultados/lacunaridad_atomos.csv"); f, a = plt.subplots(figsize=(11, 3.8)); B = np.linspace(0, .012, 41)
    for o, c, s in ((1, VERDE, "átomos verdaderos"), (0, ROJO, "átomos inventados")): v = t[t.ok == o].lac_limpia - 1; a.hist(v.clip(0, .012), B, weights=np.full(len(v), 100 / len(v)), color=c, alpha=.6, label=f"{s} ({len(v)})")
    a.set(title="Los átomos inventados tienen lacunaridad BAJA: son manchas más planas", xlabel="lacunaridad local en el átomo (menos 1)", ylabel="% de átomos"); a.legend(frameon=False); plt.tight_layout(); plt.show()


def _tela(a, p, E, t, corte=.12):
    a.set_autoscale_on(False); [a.plot(*p[[i, j]].T, c="#7fb2f0", lw=1) for i, j in zip(E[0], E[1])] if E is not None else None; T = np.nan_to_num(t["tension"], nan=0); s = T > corte; a.scatter(*p[~s].T, s=22, c="white", edgecolors=AZUL); a.scatter(*p[s].T, s=90, marker="D", facecolors="none", edgecolors="#ff7a2f", linewidths=2); return int(s.sum())
def tela_en_vivo(n=2):
    """Los atomos unidos como una tela. Se corre uno a proposito: la tela lo delata, y si la dejamos corregir, borra el defecto."""
    _, niv, x, q = banco.datos()[n]; p = buscador(cruce(x))["xy"]; d = cKDTree(p).query(p, 5)[0]; t = malla.tela(p); g = np.where((t["apoyo"] >= 5) & (p > 30).all(1) & (p < 98).all(1))[0]; g = g if len(g) else np.arange(len(p)); i = int(g[len(g) // 2]); paso = d[i, 1]; w = p.copy(); w[i] += np.array([.7, .7]) * .3 * paso; E1, E2 = malla.aristas(p), malla.aristas(w); z = malla.relaja(w, E2, 1.); c = cruce(x)
    f, e = plt.subplots(1, 3, figsize=(18, 6.2))
    for a, (pp, EE, tt) in zip(e, ((p, E1, "1. Tela sobre la foto"), (w, E2, "2. Corremos un átomo: se tensa"), (z, malla.aristas(z), "3. Si la malla corrige"))):
        _im(a, c, tt); k = _tela(a, pp, EE, malla.tela(pp)); a.set_title(f"{tt} ({k} tensos)" if a is not e[2] else f"{tt}: lo devuelve {100 * (1 - np.hypot(*(z[i] - p[i])) / np.hypot(*(w[i] - p[i]))):.0f} %", fontsize=12); a.scatter(*pp[i], s=420, facecolors="none", edgecolors="#ffd43b", linewidths=2)
    plt.tight_layout(); plt.show()


def ver(nombre, ancho=1100): display(Image(filename=str(AQUI / f"imagenes/{nombre}.jpg"), width=ancho))
def visor3d(alto=820): display(HTML(f'<iframe srcdoc="{html.escape((AQUI / "imagenes/visor3d.html").read_text(encoding="utf8"))}" style="width:100%;height:{alto}px;border:0;border-radius:8px"></iframe>'))
def prueba_de_memoria():
    M = ["Gaussiano", "Limpiar", "Localizar", "Cruce", "Localizar, entrenó\ncon media foto"]; b, h = [0, 0, 0, 0, 100], [2, 28, 53, 42, 100]; f, a = plt.subplots(figsize=(13, 4.4)); x = np.arange(5); a.bar(x - .2, h, .38, color=VERDE, label="encuentra el átomo que SÍ está"); a.bar(x + .2, b, .38, color=ROJO, label="dibuja el átomo que BORRAMOS"); [a.text(i - .2, v + 2, f"{v} %", ha="center") for i, v in enumerate(h)]; [a.text(i + .2, v + 2, f"{v} %", ha="center") for i, v in enumerate(b)]; a.set_xticks(x, M); a.set(ylim=(0, 118), title="Átomos tenues de BiFeO3: una red con F1 de 0,99 que responde de memoria"); a.set_yticks([]); a.legend(frameon=False, loc="upper left"); plt.tight_layout(); plt.show()
def mejoras(): t = pd.read_csv(AQUI / "resultados/mejoras.csv").fillna(""); t.index += 1; return t.style.set_properties(**{"text-align": "left", "white-space": "normal"})
