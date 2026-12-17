"""Nuestra receta de entrenamiento, la misma que corre en AWS (train_atoms.py). Cambia la red, no la receta.

import receta, redes
receta.cargar()                                   # escenas sinteticas casi limpias
red = receta.entrenar(redes.crear("resunet"), pasos=8000)     # objetivo="mapa" para localizar sin limpiar

Loss = L1 + 0.03 * (perdidos + inventados + 0.5 * movidos) + 0.1 * lacunaridad
"""
import copy, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, torch.nn.functional as T

dev = "cuda" if torch.cuda.is_available() else "cpu"
h = SimpleNamespace(bs=32,          # imagenes por paso
                    lam=.03,        # peso de perdidos + inventados + movidos
                    mu=.1,          # peso de la lacunaridad
                    defects=.8,     # fraccion de escenas con columnas quitadas o corridas
                    scan=.7,        # fuerza maxima del rastro horizontal
                    white=.5)       # fraccion de imagenes SIN rastro
off = torch.arange(-2, 3, device=dev).float(); X = Q = None; H = 128


def cargar(ruta=Path(__file__).parent / "datos" / "entrenamiento.npz"):
    global X, Q
    d = np.load(ruta); X = (torch.tensor(d["x"], dtype=torch.float32) / 255 * torch.tensor(d["alto"] - d["bajo"])[:, None, None] + torch.tensor(d["bajo"])[:, None, None])[:, None].float().to(dev); Q = torch.tensor(d["q"], dtype=torch.float32).to(dev); print("escenas de entrenamiento:", len(X))


# ---- datos: aumentos, defectos y ruido ----
def batch():
    i = torch.randint(len(X), (h.bs,), device=dev); x, q = X[i], Q[i]; b = h.bs
    s = torch.where(torch.rand(b, device=dev) < .5, torch.ones(b, device=dev), 1 + torch.rand(b, device=dev)); c = (H / s) / 2 + torch.rand(2, b, device=dev) * (H - H / s)   # recorte ampliado x1 a x2
    fx, fy, tr = [torch.where(torch.rand(b, device=dev) < .5, -1., 1.) for _ in range(3)]; tr = tr > 0
    g = (torch.arange(H, device=dev) + .5 - H / 2); yy, xx = torch.meshgrid(g, g, indexing="ij"); u, v = [torch.where(tr[:, None, None], a, d) for a, d in ((xx, yy), (yy, xx))]
    sx, sy = u * (fx / s)[:, None, None] + c[0][:, None, None], v * (fy / s)[:, None, None] + c[1][:, None, None]
    x = T.grid_sample(x, torch.stack([sx, sy], -1) * 2 / H - 1, mode="bicubic", padding_mode="reflection", align_corners=False)
    uq, vq = (q[..., 0] + .5 - c[0][:, None]) * (s * fx)[:, None], (q[..., 1] + .5 - c[1][:, None]) * (s * fy)[:, None]; qx, qy = torch.where(tr[:, None], uq, vq), torch.where(tr[:, None], vq, uq); q2 = torch.stack([qx, qy], -1) + H / 2 - .5
    ok = (q[..., 0] > -50) & (q2 > -.49).all(-1) & (q2 < H - .51).all(-1); return defects(x, q2, ok) if h.defects else (x, q2, ok)


def defects(x, q, ok):
    """En una fraccion de las escenas quita columnas (y a la mitad las vuelve a poner corridas): la red debe respetar el defecto, no completar el patron."""
    b = len(x); g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); x, q, ok = x.clone(), q.clone(), ok.clone(); big = torch.where(ok[..., None], q, torch.full_like(q, 1e4))
    for _ in range(3):
        use = torch.rand(b, device=dev) < h.defects; k = torch.multinomial(ok.float() + 1e-6, 1)[:, 0]; a = torch.arange(b, device=dev); use &= ok[a, k]; c = q[a, k]
        d = (big - c[:, None]).norm(dim=-1); d[a, k] = 1e4; nn = d.amin(1); use &= (nn > 5) & (nn < 40); rad = (nn.clamp(max=40) * .55)[:, None, None]
        R_ = torch.sqrt((xx - c[:, 0, None, None]) ** 2 + (yy - c[:, 1, None, None]) ** 2); w = ((rad - R_) / 1.5 + .5).clamp(0, 1); ring = (R_ - rad).abs() < 1
        bg = torch.nanquantile(torch.where(ring, x[:, 0], torch.nan).flatten(1), .25, dim=1).nan_to_num(0.)[:, None, None]; spot = ((x[:, 0] - bg) * w).clamp_min(0); spot = spot * use[:, None, None]; x[:, 0] -= spot
        mv = use & (torch.rand(b, device=dev) < .5); th = torch.rand(b, device=dev) * 2 * np.pi; v = torch.stack([th.cos(), th.sin()], -1) * (nn.clamp(max=40) * (.1 + .25 * torch.rand(b, device=dev)))[:, None]
        G = torch.stack([(xx[None] - v[:, 0, None, None] + .5) * 2 / H - 1, (yy[None] - v[:, 1, None, None] + .5) * 2 / H - 1], -1); sh = T.grid_sample(spot[:, None], G, mode="bicubic", align_corners=False)[:, 0].clamp_min(0); x[:, 0] += sh * mv[:, None, None]
        n = c + v; inside = ((n > 0) & (n < H - 1)).all(-1); q[a, k] = torch.where(mv[:, None], n, c); ok[a, k] = torch.where(use, mv & inside, ok[a, k]); big = torch.where(ok[..., None], q, torch.full_like(q, 1e4))
    return x, q, ok


def shot(x):  # ruido de conteo con dosis al azar + lectura gaussiana
    b = len(x); pk = torch.exp(torch.rand(b, 1, 1, 1, device=dev) * (np.log(150) - np.log(1.5)) + np.log(1.5)); rd = .08 * torch.rand(b, 1, 1, 1, device=dev) ** 2
    ped = .6 * torch.rand(b, 1, 1, 1, device=dev) ** 2 if h.scan else 0.   # fondo con grano propio, como el soporte real
    c = (x - x.amin((2, 3), keepdim=True)).clamp_min(0); z = torch.poisson((c + ped) * pk + .1) / pk + rd * torch.randn_like(x)
    if not h.scan: return z
    # rastro del detector en la direccion de barrido (horizontal): medido en series reales, correlacion 0,34 a 0,53 con el vecino y ~0 en vertical
    n = z - c - ped; a = h.scan * torch.rand(b, 1, 1, 1, device=dev) * (torch.rand(b, 1, 1, 1, device=dev) >= h.white); k = torch.arange(4, -1, -1, device=dev).float(); ker = torch.where(k == 0, torch.ones_like(a), a ** k).view(b, 1, 1, 5)
    return c + T.conv2d(T.pad(n, (4, 0, 0, 0)).transpose(0, 1), ker, groups=b).transpose(0, 1)


def noisy(x): z = shot(x); q = torch.quantile(z.flatten(1), torch.tensor([.01, .99], device=dev), dim=1); return (z - q[0][:, None, None, None]) / (q[1] - q[0]).clamp_min(.05)[:, None, None, None]


# ---- loss ----
def onorm(y):
    q = torch.quantile(y.flatten(1), torch.tensor([.01, .99], device=dev), dim=1); return (y - q[0][:, None, None, None]) / (q[1] - q[0]).clamp_min(1e-3)[:, None, None, None]


def sample(y, gx, gy): return T.grid_sample(y, torch.stack([(gx + .5) * 2 / H - 1, (gy + .5) * 2 / H - 1], -1), mode="nearest", padding_mode="border", align_corners=False)[:, 0]


def atom_loss(y, q, ok):
    y = onorm(y); n = ok.sum().clamp_min(1); c = q.round().clamp(0, H - 1); ox, oy = off.repeat(5), off.repeat_interleave(5)
    gx, gy = c[..., 0:1] + ox, c[..., 1:2] + oy; inside = (gx >= 0) & (gx < H) & (gy >= 0) & (gy < H); v = sample(y, gx, gy)             # parches 5x5 de cada columna
    core = ((ox.abs() <= 1) & (oy.abs() <= 1)); miss = T.relu(.45 - v.masked_fill(~(inside & core), -9).amax(-1))                           # perdida: pico por debajo del umbral, con margen
    w = (v - v.masked_fill(~inside, 9).amin(-1, keepdim=True).detach()).clamp_min(0) * inside; t = w.sum(-1).clamp_min(1e-3); px, py = (w * gx).sum(-1) / t, (w * gy).sum(-1) / t
    pos = torch.sqrt((px - q[..., 0]) ** 2 + (py - q[..., 1]) ** 2 + 1e-4)                                                                    # movida: mismo centro de masa que el oficial
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(H, device=dev), indexing="ij"); far = torch.ones(len(y), H, H, dtype=torch.bool, device=dev)
    d = torch.cdist(torch.stack([xx, yy], -1).reshape(1, -1, 2).float().expand(len(y), -1, -1), torch.where(ok[..., None], q, torch.full_like(q, -99.))).amin(-1).view(-1, H, H); far = d > 2.5
    peak = (y == T.max_pool2d(y, 9, 1, 4))[:, 0] & far; inv = (T.relu(y[:, 0] - .12) * peak).sum()                                            # inventada: maximo local lejos de toda columna
    return (miss * ok).sum() / n, inv / n, (pos * ok).sum() / n


def lacunarity_map(y, r, w=25, e=.05):   # caja deslizante r; <M2>/<M>^2 en ventanas de 25 px; e evita dividir por un fondo casi nulo
    M = T.avg_pool2d(y, r, 1); return torch.log((T.avg_pool2d(M ** 2, w, 4) + e) / (T.avg_pool2d(M, w, 4) ** 2 + e))


def heat(q, ok):   # "mapa de probabilidad" de atomo: mancha del mismo tamano en cada columna, sin importar su brillo
    g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); d = torch.cdist(torch.stack([xx, yy], -1).reshape(1, -1, 2).expand(len(q), -1, -1), torch.where(ok[..., None], q, torch.full_like(q, -999.))).amin(-1).view(-1, 1, H, H); return torch.exp(-d ** 2 / (2 * 1.5 ** 2))


def loss(y, x, q, ok, objetivo="limpia"):
    t = onorm(x) if objetivo == "limpia" else heat(q, ok); m, i, p = atom_loss(y, q, ok); lac = sum((lacunarity_map(onorm(y), r) - lacunarity_map(onorm(t), r)).abs().mean() for r in (3, 5, 9)) / 3
    return T.l1_loss(y, t) + h.lam * (m + i + .5 * p) + h.mu * lac


def entrenar(red, pasos=8000, objetivo="limpia", lr=1e-3, semilla=0):
    """objetivo: "limpia" (quitar ruido) o "mapa" (pintar donde hay atomos). Devuelve la red promediada (EMA)."""
    torch.manual_seed(semilla); red = red.to(dev).train(); ema = copy.deepcopy(red).eval(); opt = torch.optim.AdamW(red.parameters(), lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, pasos, pct_start=.05); t0 = time.time()
    for it in range(pasos):
        x, q, ok = batch(); L = loss(red(noisy(x)), x, q, ok, objetivo)
        if not torch.isfinite(L): opt.zero_grad(); sch.step(); continue
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), 1.); opt.step(); sch.step()
        with torch.no_grad(): [a.lerp_(b, .002 if it > 500 else .05) for a, b in zip(ema.parameters(), red.parameters())]; [a.copy_(b) for a, b in zip(ema.buffers(), red.buffers())]
        if it % max(1, pasos // 10) == 0: print(f"paso {it}/{pasos}  loss {float(L):.4f}  {time.time() - t0:.0f} s", flush=True)
    return ema
