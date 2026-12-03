import numpy as np

def generate_ray_coeff_sequence(N, h_init):
    c = 0.999
    R_h = 1
    var_e = (1 - c**2) * R_h

    gen_e = lambda N : \
        np.sqrt(var_e / 2) * (np.random.randn(N) \
            + 1j * np.random.randn(N))

    if np.isinf(h_init):
        ignore_num = int(np.ceil(1 / (1 - c)))
        h_init = 1
    else:
        ignore_num = 0

    e = gen_e(ignore_num + 1)
    for k in range(ignore_num + 1):
        h_init = c * h_init + e[k]

    h = np.zeros(N, dtype=complex)
    h[0] = h_init
    e = gen_e(N)
    for k in range(1, N):
        h[k] = c * h[k-1] + e[k]

    return h
