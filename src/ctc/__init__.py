"""Chase the Cloud."""
import os
import sys

# Windows + un-activated conda env: other DLLs on PATH (mingw/LLVM/MATLAB) can shadow the env's
# own (crashes matplotlib's Agg renderer with 0xc06d007f). Mimic `conda activate` by putting the
# env's Library/bin first.
if sys.platform == "win32":
    _libbin = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(_libbin) and not os.environ.get("PATH", "").startswith(_libbin):
        os.environ["PATH"] = _libbin + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(_libbin)
        except (AttributeError, OSError):
            pass
