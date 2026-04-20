import time
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Literal, Self, final
from multiprocessing.connection import PipeConnection

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from autogluon.timeseries.metrics import TimeSeriesScorer

from dataset import Dataset

__all__ = ["EvalMetric", "TrainingProcess", "Training", "Presets"]


class TrainingProcess(mp.Process):

    def __init__(
        self,
        _conn: PipeConnection,
        *,
        train_data: TimeSeriesDataFrame,
        target: str | None = None,
        known_covariates_names: list[str] | None = None,
        prediction_length: int = 1,
        eval_metric: str | TimeSeriesScorer | None = None,
        time_limit: int | None = None,
        presets: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._conn = _conn
        self._train_data = train_data
        self._target = target
        self._known_covariates_names = known_covariates_names
        self._prediction_length = prediction_length
        self._eval_metric = eval_metric
        self._time_limit = time_limit
        self._presets = presets

    def run(
        self,
    ) -> None:
        self._conn.send(time.time())
        tsp = TimeSeriesPredictor(
            target=self._target,
            known_covariates_names=self._known_covariates_names,
            prediction_length=self._prediction_length,
            eval_metric=self._eval_metric,
        )
        self._conn.send(tsp.path)
        tsp.fit(
            self._train_data,
            time_limit=self._time_limit,
            presets=self._presets,
        )
        self._conn.send(time.time())
        self._conn.close()


EvalMetric = Literal[
    "SQL",
    "WQL",
    "MAE",
    "MAPE",
    "MASE",
    "MSE",
    "RMSE",
    "RMSLE",
    "RMSSE",
    "SMAPE",
    "WAPE",
]
Presets = Literal[
    "fast_training",
    "medium_quality",
    "high_quality",
    "best_quality",
    "bolt_tiny",
    "bolt_mini",
    "bolt_small",
    "bolt_base",
    "chronos_tiny",
    "chronos_mini",
    "chronos_small",
    "chronos_base",
    "chronos_large",
    "chronos_ensemble",
    "chronos_large_ensemble",
]


@final
@dataclass(slots=True)
class Training:

    tp: TrainingProcess = field(kw_only=False)
    conn: PipeConnection = field(kw_only=False)
    dataset_name: str = field(kw_only=False)

    path: str | None = field(init=False, default=None)
    t0: float | None = field(init=False, default=None)
    t1: float | None = field(init=False, default=None)

    _id: int = field(init=False, default_factory=time.time_ns)

    @property
    def id(
        self,
    ) -> int:
        return self._id

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        dataset_name: str,
        *,
        target_col: str | None = None,
        prediction_length: int | None = None,
        eval_metric: EvalMetric | None = None,
        time_limit: int | None = None,
        presets: Presets | None = None,
        **kwargs,
    ) -> Self:
        # Precheck params.
        assert dataset.ready()
        assert target_col in dataset.target_cols
        assert prediction_length is None or 0 < prediction_length
        assert time_limit is None or 0 < time_limit

        conn, _conn = mp.Pipe()
        train_data = dataset.tsdf
        target = target_col
        known_covariates_names = (
            None if 0 == len(dataset.dynamic_cols) else dataset.dynamic_cols.to_list()
        )
        prediction_length = 1 if prediction_length is None else prediction_length
        tp = TrainingProcess(
            _conn,
            train_data=train_data,
            target=target,
            known_covariates_names=known_covariates_names,
            prediction_length=prediction_length,
            eval_metric=eval_metric,
            time_limit=time_limit,
            presets=presets,
            **kwargs,
        )
        return cls(
            tp,
            conn,
            dataset_name,
        )

    def ready(
        self,
    ) -> bool:
        return not self.tp.is_alive()
