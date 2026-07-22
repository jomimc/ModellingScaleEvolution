"""
Code for the canonical Melody model
* Plots empirical step-size distributions for different sets of scales and weights
* The canonical distribution is chosen as:
    Scales obtained from measurements from recordings (Vocal/Instrumental only)
    Scales obtained from measurements of instruments are excluded
    Step-sizes are weighted by scale size (so that scales with many degrees are not overrepresented)
* The canonical melody model is fitted to this distribution.
* Best fit parameters:
    I0 = 0.828 semitones
    sigma = 53.7 semitones
    L = 12.9 notes
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, norm
import seaborn as sns

from weights import get_weighted_scales  # legacy used `import sample_weights`; rebound to avoid local-variable name clash on `weights`

def plot_various_kdes(df, st='Vocal'):
    # Prune by scale type
    if st in ['Vocal', 'Instrumental', 'Theory']:
        df = df.loc[df.ScaleType==st]
    else:
        df = df.loc[df.Method==st]

    # Set up step-size grid
    X = np.arange(1, 900)

    fig, ax = plt.subplots()

    # scale-size weighted (every int equal)
    ints = np.array([x for y in df.Ints for x in y])
    Y = gaussian_kde(ints)(X)
    ax.plot(X, Y, label='Scale-size weighted')

    # scale-weighted
    weights = np.array([1/len(y) for y in df.Ints for x in y])
    Y = gaussian_kde(ints, weights=weights)(X)
    ax.plot(X, Y, label='Scale weighted')

    # region-weighted
    scale_weights = get_weighted_scales(df, 20)
    weights = np.array([w for y, w in zip(df.Ints, scale_weights) for x in y])
    Y = gaussian_kde(ints, weights=weights)(X)
    ax.plot(X, Y, label='Region weighted')

    # region-scale-weighted
    scale_weights = get_weighted_scales(df, 20)
    weights = np.array([w/len(y) for y, w in zip(df.Ints, scale_weights) for x in y])
    Y = gaussian_kde(ints, weights=weights)(X)
    ax.plot(X, Y, label='Region/scale weighted')

    ax.legend()


def get_canonical_distribution(df):
    df = df.loc[df.Method=='Recording']
    step_sizes = np.arange(1, 900)
    ints = np.array([x for y in df.Ints for x in y])
    scale_weights = get_weighted_scales(df, 20)
    weights = np.array([w/len(y) for y, w in zip(df.Ints, scale_weights) for x in y])
    prob = gaussian_kde(ints, weights=weights)(step_sizes)
    prob = prob / prob.sum()
    return step_sizes, prob

    
def _fig3_interval_probability(X: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """IS·MC interval density, normalised by trapezoidal integration."""
    Y = norm.cdf(X / 2.0, 0.0, a) ** b * np.exp(-X / c)
    return Y / np.trapz(Y, X)


def _fig3_fit_obj(params, X, Y0, c=None):
    if c is None:
        a, b, c_val = params
    else:
        a, b = params
        c_val = c
    return float(np.abs(_fig3_interval_probability(X, a, b, c_val) - Y0).sum())


def fit_canonical_model(X, Y0):
    res = minimize(
        _fig3_fit_obj, x0=[50, 20, 100], args=(X, Y0),
        bounds=[(10, 200), (1, 100), (1, 500)],
    )
    return res

