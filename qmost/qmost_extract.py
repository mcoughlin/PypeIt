"""Fibre centroiding and joint Gaussian-profile extraction shared by the 4MOST LRS calibration scripts."""
import numpy as np
from numba import njit
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

# Chebyshev domain of the 6144-pixel trimmed detector.
DOMAIN = [0, 6143]


def centroids(profile, prominence, distance, subtract_continuum=False):
    if subtract_continuum:
        profile = profile - median_filter(profile, 21)
    peaks, props = find_peaks(profile, prominence=prominence, distance=distance)
    left, middle, right = profile[peaks - 1], profile[peaks], profile[peaks + 1]
    curvature = left - 2 * middle + right
    shift = np.divide(0.5 * (left - right), curvature,
                      out=np.zeros(len(peaks)), where=curvature != 0)
    return peaks + shift, peaks, props


def nearest(sorted_values, values):
    indices = np.searchsorted(sorted_values, values).clip(1, len(sorted_values) - 1)
    return np.where(abs(sorted_values[indices] - values) <
                    abs(sorted_values[indices - 1] - values), indices, indices - 1)




@njit
def extract(image, trace, sigma):
    """Joint unweighted Gaussian-profile solve on each CCD column."""
    fibres, pixels = trace.shape
    result = np.empty((fibres, pixels), dtype=np.float32)
    weights = np.empty((fibres, 11))
    starts = np.empty(fibres, dtype=np.int64)
    diagonal, adjacent, rhs = np.zeros(fibres), np.zeros(fibres), np.zeros(fibres)
    for x in range(pixels):
        for fibre in range(fibres):
            center = trace[fibre, x]
            start = int(np.rint(center)) - 5
            starts[fibre] = start
            weights[fibre] = np.exp(-0.5 * ((np.arange(11) + start - center) / sigma[fibre, x])**2)
            weights[fibre] /= weights[fibre].sum()
            diagonal[fibre] = 0
            rhs[fibre] = 0
            for j in range(11):
                weight = weights[fibre, j]
                diagonal[fibre] += weight * weight
                rhs[fibre] += weight * image[start + j, x]
            adjacent[fibre] = 0
            if fibre:
                gap = start - starts[fibre - 1]
                for j in range(11 - gap):
                    adjacent[fibre] += weights[fibre - 1, j + gap] * weights[fibre, j]
        for fibre in range(1, fibres):
            factor = adjacent[fibre] / diagonal[fibre - 1]
            diagonal[fibre] -= factor * adjacent[fibre]
            rhs[fibre] -= factor * rhs[fibre - 1]
        result[-1, x] = rhs[-1] / diagonal[-1]
        for fibre in range(fibres - 2, -1, -1):
            result[fibre, x] = (rhs[fibre] - adjacent[fibre + 1] * result[fibre + 1, x]) / diagonal[fibre]
    return result




def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


