"""Todas las redes, con la misma forma: entra (B, 1, alto, ancho) y sale igual. Para sumar la tuya, agrega una linea a REDES."""
from pathlib import Path
import numpy as np, torch
from method.evidence import normalize
from method.third_party.restormer_arch import Restormer

dev = "cuda" if torch.cuda.is_available() else "cpu"; PESOS = Path(__file__).parent / "weights"
def _restormer(): return Restormer(inp_channels=1, out_channels=1, dim=24, num_blocks=[1, 2, 2, 3], num_refinement_blocks=1)
def _unet(n, **k): import redes_unet; return getattr(redes_unet, n)(**k)
REDES = {
    "restormer": _restormer,
    "resunet": lambda: _unet("DenoiseResUNet", base_ch=32),
    "nafnet": lambda: _unet("AtomNAFNet", width=32),
}
def crear(nombre): return REDES[nombre]()
def cargar(nombre, pesos):
    """cargar("restormer", "m_restormer.pt")"""
    r = crear(nombre); s = torch.load(PESOS / pesos, map_location="cpu", weights_only=True); r.load_state_dict(s.get("state", s)); return r.eval().to(dev)
def guardar(red, pesos): torch.save(dict(state=red.state_dict()), PESOS / pesos)
def metodo(red):
    """Convierte una red en un metodo para el banco: entra una imagen de numpy, sale otra del mismo tamano."""
    red = red.eval().to(dev)
    def f(x):
        a, b = x.shape; z = np.pad(normalize(x), ((0, -a % 16), (0, -b % 16)), mode="reflect")
        with torch.no_grad(): return red(torch.tensor(z, dtype=torch.float32, device=dev)[None, None])[0, 0].cpu().numpy().astype(float)[:a, :b]
    return f
