# =========================================================================================
# Course: Telecommunication Systems 2  (Winter Semester 2026-2027)
# School: Electrical and Computer Engineering, Technical University of Crete
#
# Author: Ioannis-Leonidas Steiakakis, Graduate Teaching Assistant  (isteiakakis@tuc.gr)
# Course Instructor: Georgios Karystinos, Professor
# =========================================================================================

import numpy as np


def is_multiple_of(x, y):
    """
    Checks if x is a multiple of y (up to insignificant floating point inaccuracies).
    """
    div = x / y
    return np.isclose(div, np.rint(div))


def gen_srrc(T, over, A, a):
    """
    h, t = gen_srrc(T, over, A, a)

    Parameters
         T :
             Nyquist parameter or symbol period (positive real number)
         over :
             oversampling factor (positive integer); equal to T/T_s where T_s
             is the sampling period)
         A :
             half duration of the pulse in symbol periods periods (positive
             integer); pulse time interval: [-A*T, A*T]
         a :
             roll-off factor (real number in [0, 1])

    Returns
         h :
             truncated SRRC pulse
         t :
             time axis of the truncated pulse
    """

    # Validate input arguments
    if not (T > 0):
        raise ValueError("Illegal value of `T`.")
    if not (over > 0 and is_multiple_of(over, 1)):
        raise ValueError("Illegal value of `over`.")
    if not (A > 0 and is_multiple_of(A, 1)):
        raise ValueError("Illegal value of `A`.")
    if not (0 <= a <= 1):
        raise ValueError("Illegal value of `a`.")

    Ts = T / over

    t = np.arange(-A * T, A * T + Ts/2, Ts)

    if a == 0:
        h = 1 / np.sqrt(T) * np.sinc(t / T)  # SRRC: case a = 0

    else: # 0 < a <= 1

        def srrc_general_formula(t):
            return (
                4 * a / (np.pi * np.sqrt(T))         #                        first fraction  -|
                *                                    #                                         |
                (                                    # -|               -|                     |
                    np.cos((1 + a) * np.pi * t / T)  #  |                |                     |
                    +                                #  |                |                     |
                    np.sin((1 - a) * np.pi * t / T)  #  |                |                     |
                    / (4 * a * t / T)                #  |                |                     |
                )                                    # _|--> numerator   |                     |
                /                                    #                   |                     |
                (1 - (4 * a * t / T) ** 2)           #     denominator  _|--> large fraction  _|--> SRRC: general formula (0 < a <= 1)
            )

        def srrc_case_t_0(t):
            return (4 * a + (1 - a) * np.pi) / (np.pi * np.sqrt(T))  # SRRC: case 0 < a <= 1, t = 0

        def srrc_case_abst_T_over_4a(t):
            return (
                a / np.sqrt(2 * T)                         #               first fraction  -|
                *                                          #                                |
                (                                          # -|                             |
                    (1 + 2/np.pi) * np.sin(np.pi/(4*a))    #  |                             |
                    + (1 - 2/np.pi) * np.cos(np.pi/(4*a))  #  |                             |
                )                                          # _|--> expression in brackets  _|--> SRRC: case 0 < a <= 1, |t| = T/(4a)
            )

        h = np.piecewise(
            t,
            [t == 0,        abs(t) == T/(4*a)],
            [srrc_case_t_0, srrc_case_abst_T_over_4a, srrc_general_formula]
        )

    return h, t


def upsample(x, n, upsampled_start_idx=0):
    """
    Upsample the 1D array x by the factor n.
    """

    # Input validation
    if not (0 <= upsampled_start_idx < n):
        raise ValueError("Illegal value of `upsampled_start_idx`.")

    y = np.zeros(len(x) * n, dtype=x.dtype)
    y[upsampled_start_idx::n] = x
    return y