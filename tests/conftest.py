"""Windows: import torch before anything else loads conda DLLs (cv2/pysteps/matplotlib); otherwise torch's
shm.dll can bind to an incompatible already-loaded DLL (WinError 127). No effect where torch is absent."""
import ctc  # noqa: F401  (sets PATH / OpenMP workaround first)

try:
    import torch  # noqa: F401
except ImportError:
    pass
