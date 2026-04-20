import copy
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Self, final

import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame
from autogluon.timeseries.dataset.ts_dataframe import ITEMID, TIMESTAMP

__all__ = ["Dataset"]


@final
@dataclass(slots=True)
class Dataset:

    _tsdf: TimeSeriesDataFrame = field(kw_only=False)
    _itemid_col: str = field(kw_only=False)
    _timestamp_col: str = field(kw_only=False)
    _target_cols: pd.Index = field(kw_only=True, default_factory=lambda: pd.Index([]))
    _dynamic_cols: pd.Index = field(kw_only=True, default_factory=lambda: pd.Index([]))
    _static_cols: pd.Index = field(kw_only=True, default_factory=lambda: pd.Index([]))

    _cached_tsdf: TimeSeriesDataFrame | None = field(
        init=False, default=None, repr=False, hash=False, compare=False
    )
    _cached_static_feats: pd.DataFrame | None = field(
        init=False, default=None, repr=False, hash=False, compare=False
    )

    _id: int = field(init=False, default_factory=time.time_ns)

    @property
    def id(
        self,
    ) -> int:
        return self._id

    def refresh_freq(
        self,
    ) -> None:
        self._tsdf._cached_freq = None

    def refresh_tsdf(
        self,
    ) -> None:
        self._cached_tsdf = None

    def refresh_static_feats(
        self,
    ) -> None:
        self._cached_static_feats = None

    def refresh_properties(
        self,
    ) -> None:
        self.refresh_freq()
        self.refresh_tsdf()
        self.refresh_static_feats()

    # def __getitem__(
    #     self,
    #     key: Any,
    # ) -> Any:
    #     return self._tsdf[key]

    # def __setitem__(
    #     self,
    #     key: Any,
    #     value: Any,
    # ) -> None:
    #     self._tsdf[key] = value
    #     self.refresh_tsdf()

    # def __len__(
    #     self,
    # ) -> int:
    #     return len(self._tsdf)

    def __post_init__(
        self,
    ) -> None:
        self._tsdf.sort_index(inplace=True)

    @property
    def tsdf(
        self,
    ) -> TimeSeriesDataFrame:
        if self._cached_tsdf is None:
            self._cached_tsdf = self._tsdf.copy()
        return self._cached_tsdf

    @property
    def static_feats(
        self,
    ) -> pd.DataFrame | None:
        if self._tsdf._static_features is None:
            return None
        if self._cached_static_feats is None:
            self._cached_static_feats = self._tsdf.static_features.copy()
        return self._cached_static_feats

    @property
    def itemid_col(
        self,
    ) -> str:
        return self._itemid_col

    @property
    def timestamp_col(
        self,
    ) -> str:
        return self._timestamp_col

    @property
    def target_cols(
        self,
    ) -> pd.Index:
        return self._target_cols.copy()

    @property
    def dynamic_cols(
        self,
    ) -> pd.Index:
        return self._dynamic_cols.copy()

    @property
    def static_cols(
        self,
    ) -> pd.Index:
        return self._static_cols.copy()

    @property
    def freq(
        self,
    ) -> str | None:
        return self._tsdf.freq

    @property
    def itemids(
        self,
    ) -> pd.Index:
        return self._tsdf.item_ids

    @property
    def num_itemids(
        self,
    ) -> int:
        return self._tsdf.num_items

    @property
    def nums_timestamps(
        self,
    ) -> pd.Series:
        return self._tsdf.num_timesteps_per_item()

    # @property
    # def shape(
    #     self,
    # ) -> tuple[int, int]:
    #     return self._tsdf.shape

    # @property
    # def size(
    #     self,
    # ) -> int:
    #     return self._tsdf.size

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        itemid_col: str,
        timestamp_col: str,
        *,
        target_cols: str | Iterable[str] | None = None,
        dynamic_cols: str | Iterable[str] | None = None,
        static_cols: str | Iterable[str] | None = None,
        num_cpus: int = -1,
        **kwargs,
    ) -> Self:
        # Normalize params.
        if target_cols is None:
            target_cols = []
        else:  # elif target_cols is not None:
            if isinstance(target_cols, str):
                target_cols = [target_cols]
            else:  # elif not isinstance(target_cols, str):
                target_cols = list(frozenset(target_cols))
        if dynamic_cols is None:
            dynamic_cols = []
        else:  # elif dynamic_cols is not None:
            if isinstance(dynamic_cols, str):
                dynamic_cols = [dynamic_cols]
            else:  # elif not isinstance(dynamic_cols, str):
                dynamic_cols = list(frozenset(dynamic_cols))
        if static_cols is None:
            static_cols = []
        else:  # elif static_cols is not None:
            if isinstance(static_cols, str):
                static_cols = [static_cols]
            else:  # elif not isinstance(static_cols, str):
                static_cols = list(frozenset(static_cols))

        # Precheck params.
        df_cols = frozenset(df.columns)
        assert all(isinstance(col, str) for col in df_cols)
        assert itemid_col in df_cols
        assert timestamp_col in df_cols
        assert all(col in df_cols for col in target_cols)
        assert all(col in df_cols for col in dynamic_cols)
        assert all(col in df_cols for col in static_cols)

        data = df[[itemid_col, timestamp_col] + target_cols + dynamic_cols]
        static_feats = (
            None
            if 0 == len(static_cols)
            else (
                df[[itemid_col] + static_cols]
                .drop_duplicates()
                .set_index(itemid_col)
                .astype("category")
                .reset_index()
            )
        )
        _tsdf = TimeSeriesDataFrame(
            data,
            id_column=itemid_col,
            timestamp_column=timestamp_col,
            static_features=static_feats,
            num_cpus=num_cpus,
            **kwargs,
        )
        _itemid_col = itemid_col
        _timestamp_col = timestamp_col
        _target_cols = pd.Index(target_cols).sort_values()
        _dynamic_cols = pd.Index(dynamic_cols).sort_values()
        _static_cols = pd.Index(static_cols).sort_values()
        return cls(
            _tsdf,
            _itemid_col,
            _timestamp_col,
            _target_cols=_target_cols,
            _dynamic_cols=_dynamic_cols,
            _static_cols=_static_cols,
        )

    def to_df(
        self,
    ) -> pd.DataFrame:
        df = pd.DataFrame(self._tsdf)
        if self._tsdf._static_features is not None:
            df = df.join(pd.DataFrame(self._tsdf.static_features))
        df.index = df.index.set_names(
            {ITEMID: self._itemid_col, TIMESTAMP: self._timestamp_col}
        )
        return df

    def slice(
        self,
        start: int | pd.Timestamp | None,
        stop: int | pd.Timestamp | None,
        *,
        inplace: bool = False,
    ) -> Self | None:
        # Precheck params.
        if (
            isinstance(start, int)
            and isinstance(stop, pd.Timestamp)
            or isinstance(start, pd.Timestamp)
            and isinstance(stop, int)
        ):
            raise TypeError(
                "The start and stop arguments must be as the same type (int or pandas.Timestamp)."
            )

        # Get a new instance of `TimeSeriesDataFrame`.
        if isinstance(start, int) or isinstance(stop, int):
            _tsdf = self._tsdf.slice_by_timestep(start, stop)
        else:  # elif not (isinstance(start, int) or isinstance(stop, int)):
            start = pd.Timestamp.min if start is None else start
            stop = pd.Timestamp.max if stop is None else stop
            _tsdf = self._tsdf.slice_by_time(start, stop)

        # Return by whether `inplace`.
        if inplace:
            self._tsdf = _tsdf
            self.refresh_tsdf()
            res = None
        else:  # elif not inplace:
            res = Dataset(
                _tsdf,
                self._itemid_col,
                self._timestamp_col,
                _target_cols=self._target_cols,
                _dynamic_cols=self._dynamic_cols,
                _static_cols=self._static_cols,
            )
        return res

    def convertfreq(
        self,
        freq: str | pd.DateOffset,
        *,
        agg_numeric: str = "mean",
        agg_categorical: str = "first",
        num_cpus: int = -1,
        chunk_size: int = 100,
        inplace: bool = False,
        **kwargs,
    ) -> Self | None:
        # Get a new instance of `TimeSeriesDataFrame`.
        _tsdf = self._tsdf.convert_frequency(
            freq,
            agg_numeric=agg_numeric,
            agg_categorical=agg_categorical,
            num_cpus=num_cpus,
            chunk_size=chunk_size,
            **kwargs,
        )

        # Return by whether `inplace`.
        if inplace:
            self._tsdf = _tsdf
            self.refresh_tsdf()
            res = None
        else:  # elif not inplace:
            res = Dataset(
                _tsdf,
                self._itemid_col,
                self._timestamp_col,
                _target_cols=self._target_cols,
                _dynamic_cols=self._dynamic_cols,
                _static_cols=self._static_cols,
            )
        return res

    def dropna(
        self,
        *,
        axis: Literal["index", "columns"] | Literal[0, 1] = 0,
        how: Literal["any", "all"] | None = None,
        thresh: int | None = None,
        subset: str | Iterable[str] | None = None,
        inplace: bool = False,
    ) -> Self | None:
        # Normalize params.
        if how is None and thresh is None:
            how = "any"
        if subset is None:
            pass
        else:  # elif subset is not None:
            if isinstance(subset, str):
                subset = [subset]
            else:  # elif not isinstance(subset, str):
                subset = list(frozenset(subset))

        # Precheck params.
        if how is not None and thresh is not None:
            raise TypeError(
                "You cannot set both the how and thresh arguments at the same time."
            )

        # Get a new instance of `TimeSeriesDataFrame`.
        kwargs = {"axis": axis, "subset": subset}
        if how is not None:
            kwargs["how"] = how
        else:  # elif thresh is not None:
            kwargs["thresh"] = thresh
        _tsdf = TimeSeriesDataFrame(
            pd.DataFrame(self._tsdf).dropna(**kwargs),
            static_features=self._tsdf.static_features,
        )

        # Return by whether `inplace`.
        if inplace:
            self._tsdf = _tsdf
            self.refresh_tsdf()
            res = None
        else:  # elif not inplace:
            res = Dataset(
                _tsdf,
                self._itemid_col,
                self._timestamp_col,
                _target_cols=self._target_cols,
                _dynamic_cols=self._dynamic_cols,
                _static_cols=self._static_cols,
            )
        return res

    def fillna(
        self,
        cols: str | Iterable[str],
        *,
        method: Literal["auto", "ffill", "bfill", "constant", "interpolate"] = "auto",
        value: float = 0.0,
        inplace: bool = False,
    ) -> Self | None:
        # Normalize params.
        if isinstance(cols, str):
            cols = [cols]
        else:  # elif not isinstance(cols, str):
            cols = list(frozenset(cols))

        # Get a new instance of `TimeSeriesDataFrame`.
        cols_other = self._tsdf.columns.difference(cols, sort=False)
        _tsdf_other = self._tsdf[cols_other]
        _tsdf = self._tsdf[cols].fill_missing_values(method=method, value=value)
        for col in cols_other:
            _tsdf[col] = _tsdf_other[col]

        # Return by whether `inplace`.
        if inplace:
            self._tsdf = _tsdf
            self.refresh_tsdf()
            res = None
        else:  # elif not inplace:
            res = Dataset(
                _tsdf,
                self._itemid_col,
                self._timestamp_col,
                _target_cols=self._target_cols,
                _dynamic_cols=self._dynamic_cols,
                _static_cols=self._static_cols,
            )
        return res

    def copy(
        self,
        *,
        deep: bool = True,
    ) -> Self:
        return copy.deepcopy(self) if deep else copy.copy(self)

    def split(
        self,
        timestamp: pd.Timestamp,
    ) -> tuple[Self, Self]:
        lo_tsdf, hi_tsdf = self._tsdf.split_by_time(timestamp)
        lo = Dataset(
            lo_tsdf,
            self._itemid_col,
            self._timestamp_col,
            _target_cols=self._target_cols,
            _dynamic_cols=self._dynamic_cols,
            _static_cols=self._static_cols,
        )
        hi = Dataset(
            hi_tsdf,
            self._itemid_col,
            self._timestamp_col,
            _target_cols=self._target_cols,
            _dynamic_cols=self._dynamic_cols,
            _static_cols=self._static_cols,
        )
        return lo, hi

    def ready(
        self,
        *,
        refresh_freq: bool = True,
    ) -> bool:
        if refresh_freq:
            self.refresh_freq()
        if self.freq is None:
            return False
        return True


if __name__ == "__main__":
    df = pd.read_csv(r"./csv/his_data_15_17_test.csv")
    df["区域名称"] = df["地市名称"] + "-" + df["区域名称"]

    dataset = Dataset.from_df(
        df,
        itemid_col="区域编码",
        timestamp_col="数据时间",
        target_cols="功率",
        dynamic_cols=["总辐照度", "直射辐照", "散射辐照", "温度"],
        static_cols=["地市名称", "地市编码", "区域名称", "容量"],
    )

    print("===== TEST =====")
    print(dataset)
    print("-" * 10)
    print("dataset.freq:")
    print(dataset.freq)
    print("-" * 10)
    print("dataset.itemids:")
    print(dataset.itemids)
    print("-" * 10)
    print("dataset.num_itemids:")
    print(dataset.num_itemids)
    print("-" * 10)
    print("dataset.static_feats:")
    print(dataset.static_feats)
    print("-" * 10)

    timestamp = pd.Timestamp("2024-04-17 12:00:00")
    train_data, test_data = dataset.split(timestamp)
    print(len(train_data.tsdf), len(test_data.tsdf))

    print(train_data.tsdf.head(20))
    print(f"{train_data.ready() = }")

    # train_data.fillna(train_data.target_cols, method='interpolate', inplace=True)
    train_data.dropna(inplace=True)

    print(train_data.tsdf.head(20))
    print(f"{train_data.ready() = }")

    train_data.convertfreq("30min", inplace=True)

    print(train_data.tsdf.head(20))
    print(f"{train_data.ready() = }")

    train_data.slice(pd.Timestamp("2024-04-15 12:00:00"), None, inplace=True)

    print(train_data.tsdf.head(20))
    print(f"{train_data.ready() = }")

    df = train_data.to_df()
    print(df)
