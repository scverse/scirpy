import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cycler import cycler
from mudata import MuData

from scirpy import pl
from scirpy.util import DataHandler


@pytest.fixture
def test_df():
    return pd.DataFrame.from_dict(
        {
            "ct1": {"A": 3.0, "B": 1.0, "C": 4},
            "ct2": {"A": 0.0, "B": 1.0, "C": 2.5},
        },
        orient="index",
    )


@pytest.fixture
def test_dict():
    return {
        "ct1": np.array([2, 3, 4, 5, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7]),
        "ct2": np.array([4, 5, 6, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 2, 3, 4, 5, 3]),
        "ct3": np.array([2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7]),
    }


@pytest.fixture
def adata_obs():
    adata = AnnData(obs=pd.DataFrame().assign(col1=["foo", "foo", "bar", "bar"], col2=["foo", "nan", "xxx", "nan"]))
    return adata


def test_get_color(adata_obs):
    # alphabeteical order
    col1_color = {"bar": "#8dd3c7", "foo": "#ffed6f"}
    col2_color = {"foo": "#1f77b4", "nan": "#ff7f0e", "xxx": "#2ca02c"}
    assert pl.styling._get_colors(DataHandler(adata_obs), "col1", palette="Set3") == col1_color
    assert pl.styling._get_colors(DataHandler(adata_obs), "col2") == col2_color
    # check that it is the same color on repeated calling, even without specifying
    # the palette
    assert pl.styling._get_colors(DataHandler(adata_obs), "col1") == col1_color
    assert pl.styling._get_colors(DataHandler(adata_obs), "col2") == col2_color


def test_get_color_mudata_and_anndata_view(adata_obs):
    group = pd.Categorical(["foo", "foo", "bar", "bar"], categories=["foo", "bar"], ordered=True)
    adata_obs.obs["col1"] = group
    mdata = MuData({"airr": adata_obs.copy()})
    mdata.obs["col1"] = group

    expected = {"foo": "#8dd3c7", "bar": "#ffed6f"}
    view = adata_obs[:]
    assert pl.styling._get_colors(DataHandler(view), "col1", palette="Set3") == expected
    mdata_handler = DataHandler(mdata, airr_mod="airr")
    assert pl.styling._get_colors(mdata_handler, "col1", palette="Set3") == expected
    assert pl.styling._get_colors(mdata_handler, "col1") == expected


def test_get_color_normalizes_cached_rgba_and_preserves_aliases(adata_obs):
    handler = DataHandler(adata_obs)
    adata_obs.uns["col1_colors"] = np.array([[1, 0, 0, 0.5], [0, 0, 1, 1]])
    assert pl.styling._get_colors(handler, "col1") == {"bar": "#ff000080", "foo": "#0000ff"}
    adata_obs.uns["col1_colors"] = ["orchid3", "red"]
    assert pl.styling._get_colors(handler, "col1") == {"bar": "#b452cd", "foo": "red"}
    assert pl.styling._get_colors(handler, "col1", palette=["grey50", "red"]) == {"bar": "#7f7f7f", "foo": "#ff0000"}


def test_get_color_recovers_from_invalid_cache_without_rc_color_cycle(adata_obs, caplog):
    adata_obs.uns["col1_colors"] = ["invalid-color", "red"]
    with plt.rc_context({"axes.prop_cycle": cycler(linestyle=["-", "--"])}):
        colors = pl.styling._get_colors(DataHandler(adata_obs), "col1")
    assert colors is not None and set(colors) == {"bar", "foo"}
    assert list(colors.values()) == adata_obs.uns["col1_colors"]
    assert "Invalid stored colors for 'col1'" in caplog.text


def test_bar(test_df):
    pl.base.bar(test_df)
    p = pl.base.bar(test_df, style=None)
    assert isinstance(p, plt.Axes)


def test_line(test_df):
    p = pl.base.line(test_df)
    assert isinstance(p, plt.Axes)


def test_barh(test_df):
    p = pl.base.barh(test_df)
    assert isinstance(p, plt.Axes)


def test_ol_scatter(test_df):
    test_df.columns = ["x", "y", "z"]
    p = pl.base.ol_scatter(test_df)
    assert isinstance(p, plt.Axes)


def test_curve(test_dict):
    # with default options
    p = pl.base.curve(test_dict)
    assert isinstance(p, plt.Axes)

    # test curve layouts
    for cl in ["overlay", "stacked", "shifted"]:
        pl.base.curve(test_dict, curve_layout=cl)

    # with shade
    pl.base.curve(test_dict, shade=True)
