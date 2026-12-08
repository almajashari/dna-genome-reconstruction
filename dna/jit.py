"""Optional Numba acceleration.

All performance-critical kernels are written in a Numba-compatible subset of
Python.  If Numba is installed they are JIT-compiled to machine code; otherwise
the same functions run as plain Python (correct, but much slower - only
suitable for small datasets).
"""
import warnings

try:  # pragma: no cover - depends on environment
    from numba import njit as _numba_njit

    HAVE_NUMBA = True

    def njit(*args, **kwargs):
        kwargs.setdefault("cache", True)
        kwargs.setdefault("nogil", True)
        if args and callable(args[0]):
            return _numba_njit(**kwargs)(args[0])
        return _numba_njit(*args, **kwargs)

except ImportError:  # pragma: no cover
    HAVE_NUMBA = False
    warnings.warn(
        "Numba not found: running kernels in pure Python (slow). "
        "Install it with `pip install numba` for large datasets.",
        RuntimeWarning,
    )

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
