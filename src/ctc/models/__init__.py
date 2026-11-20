from ctc.models.base import Forecaster


def get_model(name: str, **kwargs) -> Forecaster:
    if name == "persistence":
        from ctc.models.persistence import Persistence
        return Persistence()
    if name == "optflow":
        from ctc.models.optflow import OpticalFlow
        return OpticalFlow()
    raise KeyError(f"unknown model '{name}' (available: persistence, optflow)")
