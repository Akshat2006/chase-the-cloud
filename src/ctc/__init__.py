"""Chase the Cloud."""
import os
import sys

# Windows + un-activated conda env: other DLLs on PATH (mingw/LLVM/MATLAB) can shadow the env's
# own (crashes matplotlib's Agg renderer with 0xc06d007f). Mimic `conda activate` by putting the
# env's Library/bin first.
if sys.platform == "win32":
    # The pip CPU torch wheel ships Intel's libiomp5md.dll and conda-forge packages load LLVM libomp:
    # Intel's runtime aborts when it sees the other one. Local debugging only (Kaggle runs Linux).
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _libbin = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(_libbin) and not os.environ.get("PATH", "").startswith(_libbin):
        os.environ["PATH"] = _libbin + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(_libbin)
        except (AttributeError, OSError):
            pass
