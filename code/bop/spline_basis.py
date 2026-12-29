"""B-spline basis functions, interval integrals, and exposure contrast validation."""
import numpy as np
from scipy.interpolate import BSpline


def intervals(a):
    """A vector denotes a set of points. Use shape (n,2) for intervals."""
    a = np.atleast_1d(np.asarray(a, float))
    if a.ndim == 1:
        a = np.column_stack([a, a])
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or (a[:, 0] > a[:, 1]).any():
        raise ValueError("expected finite ordered point / interval exposures")
    return a


def check_scale(a, b, delta_ugm3, *, y=None, se=None, effect=None, lower=None, upper=None):
    """Verify that continuous exposure coordinates match the converted reporting increment."""
    a, b = intervals(a), intervals(b)
    delta = np.broadcast_to(np.asarray(delta_ugm3, float), (len(a),))
    if a.shape != b.shape or not (delta > 0).all() or not (
            np.abs(b.mean(1) - a.mean(1) - delta) < 1e-9).all():
        raise AssertionError("contrast span must match the original converted increment")
    if any(z is not None for z in (y, se, effect, lower, upper)):
        vals = np.array([np.broadcast_to(np.asarray(z, float), delta.shape)
                         for z in (y, se, effect, lower, upper)])
        ly, s, rr, lo, hi = vals
        if (not np.isfinite(vals).all() or not np.all((lo > 0) & (lo <= rr) & (rr <= hi)
                                                        & (hi > lo) & (s > 0)) or
            np.any(np.abs(ly - np.log(rr)) >= 1e-9) or
            np.any(np.abs(s - (np.log(hi)-np.log(lo))/3.92) >= 1e-9)):
            raise AssertionError("unscaled original log RR and SE required")


class IntervalBSpline:
    """Knots include the domain endpoints. The penultimate knot starts the
    right linear tail. Omit the constant direction so contrasts are identified.
    Extrapolation below the lower boundary is not supported.
    """
    def __init__(self, knots, degree=3, x_ref=None, r_linear=True):
        t = np.asarray(knots, float)
        if degree not in (2, 3) or t.ndim != 1 or len(t) < 2+int(r_linear) or not (
                np.isfinite(t).all() and (np.diff(t) > 0).all()):
            raise ValueError("degree 2/3 and strictly increasing breakpoints required")
        self.knots, self.degree, self.r_linear = t, degree, r_linear
        self.left = t[0]
        self.end = t[-2] if r_linear else t[-1]
        self.x_ref = self.left if x_ref is None else float(x_ref)
        self.breaks = t[:-1] if r_linear else t
        full = np.pad(self.breaks, degree, mode="edge")
        self.ncoef = len(full)-degree-2
        self.spl = BSpline(full, np.eye(self.ncoef+1)[:, 1:], degree, extrapolate=False)
        self.anti = self.spl.antiderivative()
        self.anchor = self._raw(self.x_ref, 0)

    def _raw(self, x, derivative):
        x = np.asarray(x, float)
        if not np.isfinite(x).all() or x.min() < self.left or (not self.r_linear and x.max() > self.end):
            raise ValueError("outside spline support")
        knot = np.minimum(x, self.end)
        excess = (x-knot)[..., None]
        if derivative == -1:
            return (self.anti(knot) + excess*self.spl(self.end)
                    + .5*excess**2*self.spl(self.end, 1))
        if derivative == 0:
            return self.spl(knot) + excess*self.spl(self.end, 1)
        if derivative == 1:
            return self.spl(knot, 1)
        if derivative < 0:
            raise ValueError("invalid order")
        if derivative > self.degree:
            return np.zeros((*x.shape, self.ncoef))
        return np.where(excess > 0, 0., self.spl(knot, derivative))

    def design(self, x, derivative=0):
        value = self._raw(x, derivative)
        return value if derivative else value-self.anchor

    def average(self, x):
        lo, hi = intervals(x).T
        out = self.design(lo)
        mask = hi > lo
        if mask.any():
            l, h = lo[mask], hi[mask]
            out[mask] = ((self._raw(h, -1) - self._raw(l, -1))/(h-l)[:, None] - self.anchor)
        return out

    def contrast(self, a, b):
        A, B = self.average(a), self.average(b)
        if A.shape != B.shape:
            raise ValueError("one reference interval per exposure interval")
        return B-A

    def shape_matrix(self, size=401, concave=True):
        """Grid inequalities C beta >= 0, using all knots and left limits."""
        x = np.unique(np.r_[np.linspace(self.left, self.knots[-1], size),
                            self.breaks, np.nextafter(self.breaks[1:], self.left)])
        D = self.design(x, 1)
        return np.vstack([D, -self.design(x, 2)]) if concave else D

    def cone(self):
        """Exact equivalent of simultaneous nonnegative slope and concavity.
        Second derivatives are affine (cubic) or constant (quadratic) per span.
        It suffices to constrain their extrema and the final slope.
        """
        x = self.breaks if self.degree == 3 else self.breaks[:-1]
        return np.vstack([self.design(self.end, 1), -self.design(x, 2)])

    def prior(self, slope_sd=None, curvature_sd=None, size=201):
        """Normal penalties on maximal slope (at left under concavity) and
        grid-RMS curvature. The returned pseudo-observations have target zero.
        """
        C = []
        if slope_sd is not None:
            if not slope_sd > 0: raise ValueError("positive slope SD required")
            C.append(self.design(self.left, 1)[None, :]/slope_sd)
        if curvature_sd is not None:
            if not curvature_sd > 0: raise ValueError("positive curvature SD required")
            x = np.linspace(self.left, self.end, size)
            C.append(self.design(x, 2)/(curvature_sd*np.sqrt(size)))
        return np.vstack(C) if C else np.empty((0, self.ncoef))

