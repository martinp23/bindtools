from numba import jit
import numpy as np

@jit(nopython=True, nogil=True, cache=True)
def log_prior(val, bounds):
    for ii in range(len(val)):
        if not (bounds[ii][0] < val[ii] < bounds[ii][1]):
            return -np.inf
    return 0.0

@jit(nopython=True, nogil=True, cache=True)
def bounded_gaussian_prior(params, bounds, *, terms):
    """Add Gaussian priors given as [(index, mean, std), ...]"""
    lp = log_prior(params, bounds)
    if not np.isfinite(lp):
        return lp

    for index, mean, std in terms:
        if not 0 <= index < len(params):
            raise IndexError(f"Gaussian prior index out of range: {index}")
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("Gaussian priors require a finite mean and a positive finite std.")
        lp -= 0.5 * ((params[index] - mean) / std) ** 2
    return lp
