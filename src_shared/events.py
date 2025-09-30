import numpy as np
from scipy.signal import argrelextrema

def event_curve(E: np.ndarray) -> np.ndarray:
    """
    E: (T, D) frame embeddings
    Returns C(t) = ||E_t - E_{t-1}||_2 with C[0]=0
    """
    D = np.diff(E, axis=0, prepend=E[:1])
    C = np.linalg.norm(D, axis=1)
    return C.astype(np.float32)

def low_change_minima(C: np.ndarray, order: int = 6) -> np.ndarray:
    """
    Local minima indices of event-curve (low-change points are good splice points).
    order controls neighborhood size.
    """
    idx = argrelextrema(C, np.less_equal, order=order)[0]
    # Always include first/last as safe boundaries
    idx = np.unique(np.concatenate([[0], idx, [len(C)-1]]))
    return idx