"""Simplified Bishop factor of safety, written by the analysis notebook."""
import numpy as np


def bishop_fs(gamma, c, phi, beta, H, ru, n_slices=40, max_depth=3.0):
    """Grid search over circles from (x0,0) at/in front of the toe to (x1,H) behind the crest; lowest FS is returned."""
    b_, t = np.radians(beta), np.tan(np.radians(phi)); xc = 1/np.tan(b_)                       # lengths in units of H
    x0 = np.r_[0, -np.geomspace(.05, 5, 14)]; x1 = xc + np.r_[0.01, np.geomspace(.05, 6, 24)]
    w = np.r_[np.linspace(.01, .3, 12), np.linspace(.35, 1.0, 14)]                             # sagitta / half-chord
    A, B, S = [v.ravel() for v in np.meshgrid(x0, x1, w, indexing="ij")]
    L = np.hypot(B-A, 1.0)/2; s = S*L; R = (L**2+s**2)/(2*s); ux, uy = (B-A)/(2*L), 1/(2*L)
    cx, cy = (A+B)/2 - uy*(R-s), .5 + ux*(R-s)                                                  # centre, above the chord
    k = (np.arange(n_slices)+.5)/n_slices; dx = (B-A)/n_slices; x = A[:, None]+(B-A)[:, None]*k
    yb = cy[:, None]-np.sqrt(np.maximum(R[:, None]**2-(x-cx[:, None])**2, 0))
    top = np.clip(x*np.tan(b_), 0, 1); h = top-yb; sa = (x-cx[:, None])/R[:, None]; ca = np.sqrt(np.maximum(1-sa**2, 1e-9))
    ok = (h > -1e-6).all(1) & (cy-R >= -max_depth) & (cy >= 1) & (np.abs(sa) < .995).all(1)
    h, sa, ca, dx = np.maximum(h[ok], 0), sa[ok], ca[ok], dx[ok][:, None]
    W = h*dx; drv = (W*sa).sum(1); g = drv > 1e-6; W, sa, ca, dx, drv = W[g], sa[g], ca[g], dx[g], drv[g]
    N = c/(gamma*H); F = np.full(len(drv), 1.5)
    for _ in range(60):
        ma = np.maximum(ca+sa*t/F[:, None], .1); Fn = ((N*dx+W*(1-ru)*t)/ma).sum(1)/drv
        if np.max(np.abs(Fn-F)) < 1e-5: break
        F = np.maximum(Fn, 1e-3)
    return float(F.min())
