"""A magnetized garnet layer between two mirrors: transmittance, and the part whose polarization has turned."""
import numpy as np
import pystratify as ps

lam = np.arange(600, 660.25, 0.5)                          # wavelength, nm
high, low, garnet = (2.1, 75.0), (1.46, 107.9), (2.3, 137.0)     # index and thickness, nm: λ/4 and λ/2 at 630 nm


def curves(gyration=0.01, pairs=4):
    pairs = int(pairs)
    magnet = (ps.Medium.gyrotropic(garnet[0], (0, 0, gyration)), garnet[1])     # magnetized along the normal
    layers = [high, low] * pairs + [magnet] + [low, high] * pairs
    media = [1.0] + [n for n, _ in layers] + [1.52]
    stack = ps.solve_anisotropic_films(media, [np.inf] + [d for _, d in layers] + [np.inf], lam)
    same, turned = (1.52 * np.abs(stack.t_ps[..., i, 0]) ** 2 for i in (0, 1))   # p light in; p and s out
    return lam, {"T": same + turned, "T_conv": turned}
