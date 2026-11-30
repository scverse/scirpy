import logging
from collections.abc import Mapping, Sequence
from itertools import cycle, islice
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from cycler import Cycler
from matplotlib.colors import to_hex, to_rgba
from mudata import MuData

try:
    from scanpy.plotting import palettes as default_palettes
except ImportError:
    from scanpy.plotting.legacy import palettes as default_palettes


from scirpy.util import DataHandler

DEFAULT_FIG_KWS = {"figsize": (3.44, 2.58), "dpi": 120}
logger = logging.getLogger(__name__)

# Preserve the historically accepted X11 and R palette names.
_COLOR_ALIASES = {
    "antiquewhite2": "#eedfcc",
    "azure3": "#c1cdcd",
    "chartreuse3": "#66cd00",
    "darkolivegreen2": "#bcee68",
    "firebrick3": "#cd2626",
    "gold2": "#eec900",
    "grey10": "#1a1a1a",
    "grey20": "#333333",
    "grey30": "#4d4d4d",
    "grey40": "#666666",
    "grey50": "#7f7f7f",
    "grey60": "#999999",
    "grey65": "#a6a6a6",
    "grey77": "#c4c4c4",
    "grey80": "#cccccc",
    "grey90": "#e5e5e5",
    "indianred 3": "#cd5555",
    "khaki2": "#eee685",
    "lightblue3": "#9ac0cd",
    "mediumorchid1": "#e066ff",
    "mediumpurple3": "#8968cd",
    "olivedrab3": "#9acd32",
    "orchid3": "#b452cd",
    "palegreen3": "#7ccd7c",
    "palevioletred3": "#cd6889",
    "plum3": "#cd96cd",
    "purple4": "#551a8b",
    "seagreen4": "#2e8b57",
    "slategray3": "#9fb6cd",
    "snow4": "#8b8989",
    "tomato2": "#ee5c42",
    "violetred": "#d02090",
    "wheat4": "#8b7e66",
    "yellow4": "#8b8b00",
}


def apply_style_to_axes(ax: plt.Axes, style: Literal["default"] | None, style_kws: dict | None) -> None:
    """Apply a predefined style to an axis object.

    Parameters
    ----------
    ax
        Axes object
    style
        Style to apply to the axes. Currently supported are `None` (disable styling)
        and `'default'` (default style).
    style_kws
        Parameters passed to :func:`scirpy.pl.styling.style_axes` which
        override the defaults provided by the style.
    """
    if style is not None:
        style_kws = {} if style_kws is None else style_kws
        if style == "default":
            return style_axes(ax, **style_kws)
        else:
            raise ValueError(f"Unknown style: {style}")


def _init_ax(fig_kws: dict | None = None) -> plt.Axes:
    fig_kws = DEFAULT_FIG_KWS if fig_kws is None else fig_kws
    _, ax = plt.subplots(**fig_kws)
    return ax


def style_axes(
    ax: plt.Axes,
    title: str = "",
    legend_title: str = "",
    xlab: str = "",
    ylab: str = "",
    title_loc: Literal["center", "left", "right"] = "center",
    title_pad: float = None,
    title_fontsize: int = 10,
    label_fontsize: int = 8,
    tick_fontsize: int = 8,
    change_xticks: bool = True,
    add_legend: bool = True,
) -> None:
    """Style an axes object.

    Parameters
    ----------
    ax
        Axis object to style.
    title
        Figure title.
    legend_title
        Figure legend title.
    xlab
        Label for the x axis.
    ylab
        Label for the y axis.
    title_loc
        Position of the plot title (can be {'center', 'left', 'right'}).
    title_pad
        Padding of the plot title.
    title_fontsize
        Font size of the plot title.
    label_fontsize
        Font size of the axis labels.
    tick_fontsize
        Font size of the axis tick labels.
    change_xticks
        REmoves ticks from x axis.
    add_legend
        Font size of the axis tick labels.
    """
    ax.set_title(title, fontdict={"fontsize": title_fontsize}, pad=title_pad, loc=title_loc)
    ax.set_xlabel(xlab, fontsize=label_fontsize)
    # ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_fontsize)
    ax.set_ylabel(ylab, fontsize=label_fontsize)
    # ax.set_yticklabels(ax.get_yticklabels(), fontsize=tick_fontsize)

    ax.set_title(title, fontdict={"fontsize": title_fontsize}, pad=title_pad, loc=title_loc)
    ax.set_xlabel(xlab, fontsize=label_fontsize)
    if change_xticks:
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_fontsize, rotation=30, ha="right")
        xax = ax.get_xaxis()
        xax.set_tick_params(length=0)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.set_ylabel(ylab, fontsize=label_fontsize)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if add_legend:
        ax.legend(
            title=legend_title,
            loc="upper left",
            bbox_to_anchor=(1.2, 1),
            title_fontsize=label_fontsize,
            fontsize=tick_fontsize,
            frameon=False,
        )


def _get_colors(
    params: DataHandler,
    obs_key: str,
    palette: str | Sequence[str] | Mapping[str, str] | Cycler | None = None,
) -> dict[str, str] | None:
    """Return colors for categorical observations stored in AnnData or MuData.

    If colors are not stored, new ones are assigned.
    """
    # required to turn into categoricals
    params.data.strings_to_categoricals()

    # we can only get a palette for columns that are now categorical. Boolean/int/... won't work
    if isinstance(params.data, MuData):
        if obs_key in params.data.obs.columns:
            uns_lookup = params.data
        else:
            uns_lookup = params.adata
    else:
        uns_lookup = params.adata
    if uns_lookup.obs[obs_key].dtype.name == "category":
        values = uns_lookup.obs[obs_key].values
        categories = values.categories  # type: ignore
        color_key = f"{obs_key}_colors"
        if palette is None:
            stored = uns_lookup.uns.get(color_key)
            if stored is not None and len(stored) >= len(categories):
                try:
                    colors = [_cached_color(color) for color in stored]
                except (TypeError, ValueError) as exc:
                    logger.warning("Invalid stored colors for %r. Using default colors. %s", obs_key, exc)
                else:
                    if any(not isinstance(raw, str) or raw != valid for raw, valid in zip(stored, colors, strict=True)):
                        uns_lookup.uns[color_key] = colors
                    return dict(zip(categories, colors, strict=False))
            palette = _default_palette(len(categories))

        if isinstance(palette, str):
            cmap = plt.get_cmap(palette)
            colors = [to_hex(color) for color in cmap(np.linspace(0, 1, len(categories)))]
        elif isinstance(palette, Mapping):
            colors = [to_hex(_resolve_color_alias(palette[category]), keep_alpha=True) for category in categories]
        else:
            if isinstance(palette, Cycler):
                if "color" not in palette.keys:
                    raise ValueError("The palette cycler must contain a 'color' key.")
                palette = palette.by_key()["color"]
            if len(palette) == 0 and len(categories) > 0:
                raise ValueError("The palette must contain at least one color.")
            colors = [to_hex(_resolve_color_alias(color)) for color in islice(cycle(palette), len(categories))]
        uns_lookup.uns[color_key] = colors
        return dict(zip(categories, colors, strict=True))


def _default_palette(size: int) -> Sequence[str]:
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if len(colors) >= size:
        return colors
    for colors in (default_palettes.default_20, default_palettes.default_28, default_palettes.default_102):
        if len(colors) >= size:
            return colors
    return ["grey"] * size


def _resolve_color_alias(color):
    return _COLOR_ALIASES.get(color, color) if isinstance(color, str) else color


def _cached_color(color) -> str:
    color = _resolve_color_alias(color)
    rgba = to_rgba(color)
    return color if isinstance(color, str) else to_hex(rgba, keep_alpha=rgba[3] != 1)
