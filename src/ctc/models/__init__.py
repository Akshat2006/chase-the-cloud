from ctc.models.base import Forecaster


def get_model(name: str, **kwargs) -> Forecaster:
    """'persistence', 'optflow', or a trained model as 'unet=path/to/best.pt' / 'flow=path/to/best.pt'."""
    if "=" in name:
        kind, ckpt = name.split("=", 1)
        if kind == "unet":
            from ctc.models.unet import UNetForecaster
            return UNetForecaster(ckpt)
        if kind == "flow":
            from ctc.models.flow import FlowForecaster
            return FlowForecaster(ckpt)
        raise KeyError(f"unknown trained model kind '{kind}'")
    if name == "persistence":
        from ctc.models.persistence import Persistence
        return Persistence()
    if name == "optflow":
        from ctc.models.optflow import OpticalFlow
        return OpticalFlow()
    raise KeyError(f"unknown model '{name}' (available: persistence, optflow)")
