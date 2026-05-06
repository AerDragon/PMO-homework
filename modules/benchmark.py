"""
CEC-2017 benchmark interface.
Wraps the cec2017 package (tilleyd/cec2017-py) into a clean callable API.
"""
import warnings
import numpy as np


def get_cec_function(func_id: int):
    """
    Return a CEC-2017 function callable by its 1-based index (1 … 28).

    The returned callable accepts a 1-D numpy array of length `dim` and
    returns a scalar float.  Console output from the underlying C extension
    is silenced via warnings filters.
    """
    import cec2017.functions as _cec

    name = f'f{func_id}'
    if not hasattr(_cec, name):
        raise ValueError(f'CEC-2017 has no function "{name}"')

    _raw = getattr(_cec, name)

    def wrapped(x: np.ndarray) -> float:
        # cec2017-py expects shape (n_solutions, dim); we pass a single solution
        x = np.asarray(x, dtype=np.float64).ravel()
        x_2d = x.reshape(1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = _raw(x_2d)
        # result is (1,) array or scalar
        if hasattr(result, '__len__'):
            return float(result[0])
        return float(result)

    wrapped.__name__ = name
    return wrapped
