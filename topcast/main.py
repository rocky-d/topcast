import datetime
import math
import multiprocessing as mp
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from dataset import Dataset
from training import Training, EvalMetric, Presets
from predicting import Predicting


def home_page() -> None:
    sess: dict[str, object] = st.session_state.setdefault("__home_page__", {})
    datasets: dict[str, Dataset] = st.session_state.get("__dataset_page__", {}).get(
        "__datasets__", {}
    )
    trainings: dict[str, Training] = st.session_state.get("__training_page__", {}).get(
        "__trainings__", {}
    )
    predictings: dict[str, Predicting] = st.session_state.get(
        "__predicting_page__", {}
    ).get("__predictings__", {})

    st.title("Home")

    s = st.text_input("Evaluate")
    if "" != s:
        with st.container(border=True):
            st.write(eval(s))
    with st.expander("info"):
        st.write(os.getcwd())
        st.write(os.getpid())
        st.write([f"{p.name=}, {p.pid=}" for p in mp.active_children()])


def dataset_page() -> None:
    sess: dict[str, object] = st.session_state.setdefault("__dataset_page__", {})
    datasets: dict[str, Dataset] = sess.setdefault("__datasets__", {})

    st.title("Dataset")
    tab_upload, tab_select = st.tabs(["Upload", "Select"])

    def dataset_page_upload_tab() -> None:
        file = st.file_uploader("Upload", type="csv", label_visibility="collapsed")
        if file is None:
            return
        df = pd.read_csv(file)
        with st.expander("View", expanded=True):
            st.markdown(f"- **Size**: {repr(df.size)}")
            st.markdown(f"- **Shape**: {repr(df.shape)}")
            df = st.data_editor(df, hide_index=False, num_rows="dynamic")
        with st.expander("Submit"):
            with st.form("__dataset_submit_form__", border=False):
                dataset_name = file.name.split(sep=".", maxsplit=1)[0]
                dataset_name = st.text_input("Dataset Name", value=dataset_name)
                df_cols = df.columns
                id_col = st.selectbox("Item Column", df_cols, index=None)
                timestamp_col = st.selectbox("Timestamp Column", df_cols, index=None)
                target_cols = st.multiselect("Target Columns", df_cols)
                dynamic_cols = st.multiselect("Dynamic Columns", df_cols)
                static_cols = st.multiselect("Static Columns", df_cols)
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == dataset_name:
                        st.error("Invalid **Dataset Name**")
                    elif dataset_name in datasets:
                        st.error(f"Duplicate **Dataset Name**: {repr(dataset_name)}")
                    elif id_col is None:
                        st.error("Invalid **Item Column**")
                    elif timestamp_col is None:
                        st.error("Invalid **Timestamp Column**")
                    else:
                        dataset = Dataset.from_df(
                            df,
                            id_col,
                            timestamp_col,
                            target_cols=target_cols,
                            dynamic_cols=dynamic_cols,
                            static_cols=static_cols,
                        )
                        datasets[dataset_name] = dataset
                        st.success(
                            f"Dataset submitted successfully: {repr(dataset_name)}"
                        )

    with tab_upload:
        dataset_page_upload_tab()

    def dataset_page_select_tab() -> None:
        dataset_name = st.selectbox(
            "Select", sorted(datasets), index=None, label_visibility="collapsed"
        )
        if dataset_name is None:
            return
        dataset = datasets[dataset_name]
        df = dataset.to_df()
        st.markdown(f"- **Ready**: {repr(dataset.ready())}")
        with st.expander("View", expanded=True):
            st.markdown(f"- **Item Column**: {repr(dataset.itemid_col)}")
            st.markdown(f"- - **Count**: {repr(dataset.num_itemids)}")
            st.markdown(f"- **Timestamp Column**: {repr(dataset.timestamp_col)}")
            st.markdown(f"- - **Frequency**: {repr(dataset.freq)}")
            st.markdown(f"- **Target Columns**: {repr(dataset.target_cols.to_list())}")
            st.markdown(
                f"- **Dynamic Columns**: {repr(dataset.dynamic_cols.to_list())}"
            )
            st.markdown(f"- **Static Columns**: {repr(dataset.static_cols.to_list())}")
            st.markdown(f"- **Size**: {repr(df.size)}")
            st.markdown(f"- **Shape**: {repr(df.shape)}")
            st.dataframe(df, hide_index=False)
        with st.expander("Plot"):
            cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
            itemids = dataset.itemids.sort_values()
            option = st.radio(
                "Figure",
                [
                    "Area",
                    "Bar",
                    "Line",
                    "Scatter",
                    "boxplot",
                    "boxenplot",
                    "stripplot",
                    "violinplot",
                    "histplot",
                    "kdeplot",
                    "heatmap",
                    "PairGrid",
                    "Map",
                ],
                index=None,
                horizontal=True,
                # captions=["Area Chart", "Bar Chart", "Line Chart", "Scatter Chart"],
                # label_visibility="collapsed",
            )
            if option in ["Area", "Bar", "Line", "Scatter"]:
                col = st.selectbox("Numeric Column", cols, index=None)
                itemids = st.multiselect("Items", itemids, max_selections=8)
                if col and itemids:
                    data = df.reset_index().pivot(
                        index=dataset.timestamp_col,
                        columns=dataset.itemid_col,
                        values=col,
                    )
                    data.columns = data.columns.astype("str", copy=False)
                    x, y = None, itemids
                    x_label, y_label = dataset.timestamp_col, col
                    if option == "Area":  # stack
                        st.area_chart(data, x=x, y=y, x_label=x_label, y_label=y_label)
                    elif option == "Bar":  # horizontal, stack
                        st.bar_chart(data, x=x, y=y, x_label=x_label, y_label=y_label)
                    elif option == "Line":
                        st.line_chart(data, x=x, y=y, x_label=x_label, y_label=y_label)
                    elif option == "Scatter":  # size
                        st.scatter_chart(
                            data, x=x, y=y, x_label=x_label, y_label=y_label
                        )
            elif option in ["boxplot", "boxenplot", "stripplot", "violinplot"]:
                col = st.selectbox("Numeric Column", cols, index=None)
                itemids = st.multiselect("Items", itemids)
                if col and itemids:
                    data = df.loc[pd.IndexSlice[itemids, :], col].reset_index(
                        dataset.itemid_col
                    )
                    figsize = 12, len(itemids)
                    x, y = col, dataset.itemid_col
                    if option == "boxplot":
                        fig = plt.figure(figsize=figsize)
                        sns.boxplot(data, x=x, y=y)
                        st.pyplot(fig)
                    elif option == "boxenplot":
                        fig = plt.figure(figsize=figsize)
                        sns.boxenplot(data, x=x, y=y)
                        st.pyplot(fig)
                    elif option == "stripplot":
                        fig = plt.figure(figsize=figsize)
                        sns.stripplot(data, x=x, y=y)
                        st.pyplot(fig)
                    elif option == "violinplot":
                        fig = plt.figure(figsize=figsize)
                        sns.violinplot(data, x=x, y=y)
                        st.pyplot(fig)
            elif option in ["histplot", "kdeplot"]:
                cols = st.multiselect("Numeric Columns", cols)
                itemids = st.multiselect("Items", itemids)
                if cols and itemids:
                    data = df.loc[pd.IndexSlice[itemids, :], cols].reset_index(
                        dataset.itemid_col
                    )
                    if 1 == len(cols):
                        ncols = 1
                        nrows = 1
                    else:
                        ncols = 2
                        nrows = math.ceil(len(cols) / ncols)
                    if option == "histplot":
                        fig, axs = plt.subplots(
                            nrows=nrows,
                            ncols=ncols,
                            squeeze=False,
                            figsize=(12, 4 * nrows),
                        )
                        fig.tight_layout(pad=2)
                        axs = axs.ravel()
                        if len(cols) < len(axs):
                            axs[-1].set_axis_off()
                        for col, ax in zip(cols, axs.ravel()):
                            sns.histplot(data, x=col, ax=ax, hue=dataset.itemid_col)
                        st.pyplot(fig)
                    elif option == "kdeplot":
                        fig, axs = plt.subplots(
                            nrows=nrows,
                            ncols=ncols,
                            squeeze=False,
                            figsize=(12, 4 * nrows),
                        )
                        fig.tight_layout(pad=2)
                        axs = axs.ravel()
                        if len(cols) < len(axs):
                            axs[-1].set_axis_off()
                        for col, ax in zip(cols, axs.ravel()):
                            sns.kdeplot(data, x=col, ax=ax, hue=dataset.itemid_col)
                        st.pyplot(fig)
            elif option == "heatmap":
                cols = st.multiselect("Numeric Columns", cols)
                _itemids = st.multiselect("Items", itemids)
                itemids = _itemids if _itemids else list(itemids)
                if cols and itemids:
                    data = df.loc[pd.IndexSlice[itemids, :], cols].corr()
                    fig = plt.figure()
                    sns.heatmap(data)
                    st.pyplot(fig)
            elif option == "PairGrid":
                cols = st.multiselect("Numeric Columns", cols)
                itemids = st.multiselect("Items", itemids)
                if cols and itemids:
                    data = df.loc[pd.IndexSlice[itemids, :], cols].reset_index(
                        dataset.itemid_col
                    )
                    fig = sns.PairGrid(data, hue=dataset.itemid_col)
                    fig.map_diag(sns.histplot)
                    fig.map_offdiag(sns.scatterplot)
                    fig.add_legend()
                    st.pyplot(fig)
            elif option == "Map":
                latitude = st.selectbox(
                    "Latitude Column", dataset.static_cols, index=None
                )
                longitude = st.selectbox(
                    "Longitude Column", dataset.static_cols, index=None
                )
                size = st.selectbox("Size Column", dataset.static_cols, index=None)
                if longitude and latitude and size:
                    data = dataset.static_feats[[latitude, longitude, size]].astype(
                        "float"
                    )
                    data[size] = (data[size] - data[size].min()) / (
                        data[size].max() - data[size].min()
                    ) * (20000 - 1000) + 1000
                    st.map(data, latitude=latitude, longitude=longitude, size=size)
        with st.expander("Update"):
            option = st.radio(
                "Action",
                ["Convert"],
                index=None,
                horizontal=True,
                captions=["Convert Frequency"],
                # label_visibility="collapsed",
            )
            if option == "Slice":  # TODO: Slice Dataset
                raise NotImplementedError()
                with st.form("__dataset_slice_form__", border=False):
                    pressed = st.form_submit_button("Confirm")
                    if pressed:
                        st.success(
                            f"Dataset updated successfully: {repr(dataset_name)}"
                        )
            elif option == "Convert":
                with st.form("__dataset_convert_form__", border=False):
                    freq = st.text_input("Frequency", value=dataset.freq)
                    agg_numeric = st.selectbox(
                        "Numeric Aggregation",
                        ["max", "min", "sum", "mean", "median", "first", "last"],
                        index=None,
                    )
                    agg_categorical = st.selectbox(
                        "Categorical Aggregation",
                        ["first", "last"],
                        index=None,
                    )
                    pressed = st.form_submit_button("Confirm")
                    if pressed:
                        if "" == freq:
                            st.error("Invalid **Frequency**")
                        elif agg_numeric is None:
                            st.error("Invalid **Numeric Aggregation**")
                        elif agg_categorical is None:
                            st.error("Invalid **Categorical Aggregation**")
                        else:
                            datasets[dataset_name] = dataset.convertfreq(
                                freq,
                                agg_numeric=agg_numeric,
                                agg_categorical=agg_categorical,
                            )
                            st.success(
                                f"Dataset updated successfully: {repr(dataset_name)}"
                            )
            elif option == "Drop":  # TODO: Drop NA
                raise NotImplementedError()
                with st.form("__dataset_drop_form__", border=False):
                    pressed = st.form_submit_button("Confirm")
                    if pressed:
                        st.success(
                            f"Dataset updated successfully: {repr(dataset_name)}"
                        )
            elif option == "Fill":  # TODO: Fill NA
                raise NotImplementedError()
                with st.form("__dataset_fill_form__", border=False):
                    pressed = st.form_submit_button("Confirm")
                    if pressed:
                        st.success(
                            f"Dataset updated successfully: {repr(dataset_name)}"
                        )
        with st.expander("Copy"):
            with st.form("__dataset_copy_form__", border=False):
                dataset_name_old = dataset_name
                dataset_name = st.text_input("Dataset Name", value=dataset_name_old)
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == dataset_name:
                        st.error("Invalid **Dataset Name**")
                    elif dataset_name in datasets:
                        st.error(f"Duplicate **Dataset Name**: {repr(dataset_name)}")
                    else:
                        datasets[dataset_name] = datasets[dataset_name_old].copy()
                        st.success(f"Dataset copied successfully: {repr(dataset_name)}")
        with st.expander("Rename"):
            with st.form("__dataset_rename_form__", border=False):
                dataset_name_old = dataset_name
                dataset_name = st.text_input("Dataset Name", value=dataset_name_old)
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == dataset_name:
                        st.error("Invalid **Dataset Name**")
                    elif dataset_name in datasets:
                        st.error(f"Duplicate **Dataset Name**: {repr(dataset_name)}")
                    else:
                        datasets[dataset_name] = datasets.pop(dataset_name_old)
                        st.success(
                            f"Dataset updated successfully: {repr(dataset_name)}"
                        )
        with st.expander("Delete"):
            with st.form("__dataset_delete_form__", border=False):
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    del datasets[dataset_name]
                    st.success(f"Dataset deleted successfully: {repr(dataset_name)}")

    with tab_select:
        dataset_page_select_tab()


def model_page() -> None:
    sess: dict[str, object] = st.session_state.setdefault("__model_page__", {})

    st.title("Model")


def training_page() -> None:
    sess: dict[str, object] = st.session_state.setdefault("__training_page__", {})
    trainings: dict[str, Training] = sess.setdefault("__trainings__", {})
    datasets: dict[str, Dataset] = st.session_state.get("__dataset_page__", {}).get(
        "__datasets__", {}
    )

    st.title("Training")
    tab_train, tab_history = st.tabs(["Train", "History"])

    def training_page_train_tab() -> None:
        with st.expander("Start", expanded=True):
            with st.form("__training_start_form__", border=False):
                training_name = st.text_input("Training Name")
                dataset_name = st.selectbox("Dataset", sorted(datasets), index=None)
                target_col = st.selectbox(
                    "Target Column",
                    [] if dataset_name is None else datasets[dataset_name].target_cols,
                    index=None,
                )
                prediction_length = st.number_input("Prediction Length", min_value=1)
                eval_metric = st.selectbox(
                    "Evaluation Metric", EvalMetric.__args__, index=None
                )
                time_limit = st.number_input("Time Limit (seconds)", min_value=0)
                presets = st.selectbox("Presets", Presets.__args__, index=None)
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if (
                        dataset_name is not None
                        and 1 == datasets[dataset_name].target_cols.size
                    ):
                        target_col = datasets[dataset_name].target_cols[0]
                    if "" == training_name:
                        st.error("Invalid **Training Name**")
                    elif training_name in trainings:
                        st.error(f"Duplicate **Training Name**: {repr(training_name)}")
                    elif dataset_name is None:
                        st.error("Invalid **Dataset**")
                    elif not datasets[dataset_name].ready():
                        st.error("**Dataset** not ready")
                    elif target_col is None:
                        st.error("Invalid **Target Column** ")
                    elif prediction_length is None:
                        st.error("Invalid **Prediction Length**")
                    elif time_limit is None:
                        st.error("Invalid **Time Limit**")
                    else:
                        dataset = datasets[dataset_name]
                        time_limit = None if 0 == time_limit else time_limit
                        training = Training.from_dataset(
                            dataset,
                            dataset_name,
                            target_col=target_col,
                            prediction_length=prediction_length,
                            eval_metric=eval_metric,
                            time_limit=time_limit,
                            presets=presets,
                        )
                        training.tp.start()
                        training.t0 = training.conn.recv()
                        training.path = training.conn.recv()
                        # training_name = (
                        #     os.path.basename(training.path)
                        #     if "" == training_name
                        #     else training_name
                        # )
                        trainings[training_name] = training
                        st.success("Training started successfully")

    with tab_train:
        training_page_train_tab()

    def training_page_history_tab() -> None:
        training_name = st.selectbox(
            "Select", sorted(trainings), index=None, label_visibility="collapsed"
        )
        if training_name is None:
            return
        training = trainings[training_name]
        st.markdown(f"- **Dataset**: {repr(training.dataset_name)}")
        st.markdown(f"- **Path**: {repr(training.path)}")
        st.markdown(f"- **Time**: {str(datetime.datetime.fromtimestamp(training.t0))}")
        exitcode = training.tp.exitcode
        if exitcode is None:
            t_delta = datetime.timedelta(seconds=int(time.time() - training.t0))
            st.markdown(f"- **Status**: Running ({str(t_delta)})")
            st.markdown(f"- **PID**: {repr(training.tp.pid)}")
            pressed = st.button("Cancel")
            if pressed:
                training.tp.terminate()
                st.success("Training cancelled successfully")
        elif 0 == exitcode:
            if not training.conn.closed:
                training.t1 = training.conn.recv()
                training.conn.close()
                training.tp._conn.close()
            t_delta = datetime.timedelta(seconds=int(training.t1 - training.t0))
            st.markdown(f"- **Status**: Finished successfully ({str(t_delta)})")
        else:  # 0 != exitcode:
            if not training.conn.closed:
                training.conn.close()
                training.tp._conn.close()
            st.markdown(f"- **Status**: Failed ({repr(exitcode)})")
        with st.expander("Log", expanded=False):
            with open(os.path.join(training.path, "logs", "predictor_log.txt")) as file:
                st.text(file.read())
        with st.expander("Rename"):
            with st.form("__training_rename_form__", border=False):
                training_name_old = training_name
                training_name = st.text_input("Training Name", value=training_name_old)
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == training_name:
                        st.error("Invalid **Training Name**")
                    elif training_name in trainings:
                        st.error(f"Duplicate **Training Name**: {repr(training_name)}")
                    else:
                        trainings[training_name] = trainings.pop(training_name_old)
                        st.success(
                            f"Training renamed successfully: {repr(training_name)}"
                        )
        with st.expander("Delete"):
            with st.form("__training_delete_form__", border=False):
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if not training.ready():
                        st.error("**Training** not finished")
                    else:
                        training.conn.close()
                        training.tp._conn.close()
                        training.tp.close()
                        del trainings[training_name]
                        st.success(
                            f"Training deleted successfully: {repr(training_name)}"
                        )

    with tab_history:
        training_page_history_tab()


def predicting_page() -> None:
    sess: dict[str, object] = st.session_state.setdefault("__predicting_page__", {})
    predictings: dict[str, Predicting] = sess.setdefault("__predictings__", {})
    trainings: dict[str, Training] = st.session_state.get("__training_page__", {}).get(
        "__trainings__", {}
    )
    datasets: dict[str, Dataset] = st.session_state.get("__dataset_page__", {}).get(
        "__datasets__", {}
    )

    st.title("Predicting")
    tab_predict, tab_history = st.tabs(["Predict", "History"])

    def predicting_page_predict_tab() -> None:
        with st.expander("Submit", expanded=True):
            with st.form("__predicting_submit_form__", border=False):
                predicting_name = st.text_input("Predicting Name")
                training_name = st.selectbox("Training", sorted(trainings), index=None)
                dataset_names = sorted(datasets)
                historic_dataset_name = st.selectbox(
                    "Historic Dataset", dataset_names, index=None
                )
                future_dataset_name = st.selectbox(
                    "Future Dataset", dataset_names, index=None
                )
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == predicting_name:
                        st.error("Invalid **Predicting Name**")
                    elif predicting_name in predictings:
                        st.error(
                            f"Duplicate **Predicting Name**: {repr(predicting_name)}"
                        )
                    elif training_name is None:
                        st.error("Invalid **Training**")
                    elif not trainings[training_name].ready():
                        st.error("**Training** not finished")
                    elif 0 != trainings[training_name].tp.exitcode:
                        st.error("**Training** failed")
                    elif historic_dataset_name is None:
                        st.error("Invalid **Historic Dataset**")
                    elif not datasets[historic_dataset_name].ready():
                        st.error("**Historic Dataset** not ready")
                    elif not (
                        future_dataset_name is None
                        or datasets[future_dataset_name].ready()
                    ):
                        st.error("**Future Dataset** not ready")
                    # elif not (
                    #     0 == datasets[historic_dataset_name].dynamic_cols.size
                    #     and future_dataset_name is None
                    #     or future_dataset_name is not None
                    #     and datasets[historic_dataset_name].dynamic_cols.equals(
                    #         datasets[future_dataset_name].dynamic_cols
                    #     )
                    # ):
                    #     st.error("**Dynamic Columns** not matched")
                    else:
                        training = trainings[training_name]
                        predicting = Predicting.from_training(
                            training,
                            training_name,
                            historic_dataset_name,
                            future_dataset_name=future_dataset_name,
                        )
                        historic_dataset = datasets[historic_dataset_name]
                        future_dataset = datasets.get(future_dataset_name)
                        predicting.predictions = predicting.tsp.predict(
                            historic_dataset.tsdf,
                            known_covariates=(
                                None if future_dataset is None else future_dataset.tsdf
                            ),
                        )
                        predictings[predicting_name] = predicting
                        st.success(f"Predicting submitted successfully")

    with tab_predict:
        predicting_page_predict_tab()

    def predicting_page_history_tab() -> None:
        predicting_name = st.selectbox(
            "Select", sorted(predictings), index=None, label_visibility="collapsed"
        )
        if predicting_name is None:
            return
        predicting = predictings[predicting_name]
        predictions = predicting.predictions
        st.markdown(f"- **Training**: {repr(predicting.training_name)}")
        st.markdown(f"- **Historic Dataset**: {repr(predicting.historic_dataset_name)}")
        st.markdown(f"- **Future Dataset**: {repr(predicting.future_dataset_name)}")

        st.text(predicting.tsp.model_best)
        st.json(predicting.tsp.model_names(), expanded=False)
        st.json(predicting.tsp.info(), expanded=False)
        st.json(predicting.tsp.fit_summary(verbosity=0), expanded=False)
        st.dataframe(predicting.tsp.leaderboard(), hide_index=False)
        # st.dataframe(predicting.tsp.feature_importance(), hide_index=False)
        # st.json(predicting.tsp.evaluate(), expanded=False)

        with st.expander("View"):
            st.markdown(f"- **Size**: {repr(predictions.size)}")
            st.markdown(f"- **Shape**: {repr(predictions.shape)}")
            st.dataframe(predictions, hide_index=False)
        with st.expander("Plot"):
            historic_dataset = datasets[predicting.historic_dataset_name]
            itemids = historic_dataset.itemids.sort_values()
            item_ids = st.multiselect(
                "Items", itemids, default=itemids[:2], max_selections=8
            )
            validation_dataset_name = st.selectbox(
                "Validation Dataset", sorted(datasets), index=None
            )
            if 0 < len(item_ids):
                data = historic_dataset.tsdf
                if validation_dataset_name is not None:
                    data = pd.concat(
                        [data, datasets[validation_dataset_name].tsdf]
                    ).drop_duplicates()
                fig = predicting.tsp.plot(
                    data,
                    predictions=predictions,
                    item_ids=item_ids,
                    max_num_item_ids=itemids.size,
                )
                st.pyplot(fig)
        with st.expander("Rename"):
            with st.form("__predicting_rename_form__", border=False):
                predicting_name_old = predicting_name
                predicting_name = st.text_input(
                    "Predicting Name", value=predicting_name_old
                )
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    if "" == predicting_name:
                        st.error("Invalid **Predicting Name**")
                    elif predicting_name in predictings:
                        st.error(
                            f"Duplicate **Predicting Name**: {repr(predicting_name)}"
                        )
                    else:
                        predictings[predicting_name] = predictings.pop(
                            predicting_name_old
                        )
                        st.success(
                            f"Predicting renamed successfully: {repr(predicting_name)}"
                        )
        with st.expander("Delete"):
            with st.form("__predicting_delete_form__", border=False):
                pressed = st.form_submit_button("Confirm")
                if pressed:
                    del predictings[predicting_name]
                    st.success(
                        f"Predicting deleted successfully: {repr(predicting_name)}"
                    )

    with tab_history:
        predicting_page_history_tab()


def main() -> None:
    st.set_page_config(
        page_title="TOPCAST",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    home_pg = st.Page(
        home_page,
        title="Home",
        default=True,
    )
    dataset_pg = st.Page(
        dataset_page,
        title="Dataset",
        url_path="dataset",
    )
    model_pg = st.Page(
        model_page,
        title="Model",
        url_path="model",
    )
    traing_pg = st.Page(
        training_page,
        title="Training",
        url_path="training",
    )
    predicting_pg = st.Page(
        predicting_page,
        title="Predicting",
        url_path="predicting",
    )
    pg = st.navigation(
        {
            "TOPCAST": [
                home_pg,
            ],
            "PANEL": [
                dataset_pg,
                # model_pg,
                traing_pg,
                predicting_pg,
            ],
        },
    )
    pg.run()


if __name__ == "__main__":
    import os
    import torch
    import matplotlib
    import matplotlib.style

    # torch.classes.__path__ = []
    torch.classes.__path__ = [os.path.join(torch.__path__[0], torch.classes.__file__)]
    matplotlib.rc("font", family="Microsoft YaHei")
    # matplotlib.style.use("dark_background")

    main()
