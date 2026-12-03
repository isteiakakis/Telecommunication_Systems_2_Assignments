import numpy as np
import scipy.special as sp

def qfunc(x):
    return .5 * sp.erfc(x / np.sqrt(2))

def compute_C_BAWGN(gamma):
    gamma = np.asarray(gamma)
    sum_dim = len(gamma.shape) # 0-based
    k = np.arange(10) + 1
    k = k.reshape((1,) * sum_dim + (-1,))

    with np.errstate(over="ignore", invalid="ignore"):
        gamma_ = gamma.reshape(gamma.shape + (1,))
        sum_terms = (-1)**k / (k*(k+1)) * qfunc(np.sqrt(gamma_) * (2*k+1)) * \
                np.exp(2*gamma_*k*(k+1))

    sum_terms[~np.isfinite(sum_terms)] = 0

    return (
        - np.sqrt(2*gamma/np.pi) * np.exp(-gamma/2) +
        (2*gamma-1) * qfunc(np.sqrt(gamma)) +
        sum_terms.sum(axis=sum_dim)
    ) * np.log2(np.e) + 1
