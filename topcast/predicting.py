import time
from dataclasses import dataclass, field
from typing import Self, final

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

from training import Training

__all__ = ["Predicting"]


@final
@dataclass(slots=True)
class Predicting:

    tsp: TimeSeriesPredictor = field(kw_only=False)
    training_name: str = field(kw_only=False)
    historic_dataset_name: str = field(kw_only=False)
    future_dataset_name: str | None = field(kw_only=True, default=None)

    predictions: TimeSeriesDataFrame | None = field(init=False, default=None)

    _id: int = field(init=False, default_factory=time.time_ns)

    @property
    def id(
        self,
    ) -> int:
        return self._id

    @classmethod
    def from_training(
        cls,
        training: Training,
        training_name: str,
        historic_dataset_name: str,
        *,
        future_dataset_name: str | None = None,
        **kwargs,
    ) -> Self:
        # Precheck params.
        assert not training.tp.is_alive()
        assert 0 == training.tp.exitcode

        tsp = TimeSeriesPredictor.load(
            training.path,
            **kwargs,
        )
        return cls(
            tsp,
            training_name,
            historic_dataset_name,
            future_dataset_name=future_dataset_name,
        )
