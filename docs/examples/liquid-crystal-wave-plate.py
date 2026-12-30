"""A planar liquid-crystal layer as a wave plate: the light it turns from s to p, against wavelength."""
import numpy as np
import pystratify as ps

lam = np.arange(400, 801, 4.0)                             # wavelength, nm
n_o, n_e = 1.52, 1.74                                      # across and along the molecules


def curves(thickness=1250.0, azimuth=45.0):
    """``thickness`` in nm; ``azimuth``: the optic axis from the plane of incidence, in degrees."""
    crystal = ps.Medium.uniaxial(n_o, n_e, tilt=np.pi / 2, azimuth=np.radians(azimuth))
    stack = ps.solve_anisotropic_films([n_o, crystal, n_o], [np.inf, thickness, np.inf], lam)
    to_p, to_s = np.abs(stack.t_ps[..., 0, 1]) ** 2, np.abs(stack.t_ps[..., 1, 1]) ** 2     # t_ps[out, in], in (p, s)
    return lam, {"T": to_p + to_s, "T_conv": to_p}
