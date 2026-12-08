from importlib import resources
from pathlib import Path
from typing import Any, Dict, Optional, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm
from PIL import Image

_FONTS_REGISTERED = False


def _resolve_fontdict(font_spec: Optional[Union[str, Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    if font_spec is None:
        return None
    if isinstance(font_spec, dict):
        return font_spec
    if isinstance(font_spec, str):
        return {'family': font_spec}
    return None


def _add_logo(fig, x: int = 0, y: int = 0) -> None:
    try:
        logo_ref = resources.files("factorlab").joinpath("systamental_logo.png")
        if logo_ref.is_file():
            with resources.as_file(logo_ref) as img_path:
                with Image.open(img_path) as im:
                    logo = im.copy()
                fig.figimage(logo, x, y, origin='upper')
    except Exception:
        pass


def add_fonts() -> None:
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    current_dir = Path(__file__).resolve().parent
    for font_dir in (current_dir / 'fonts', current_dir.parent / 'conf' / 'fonts'):
        if font_dir.exists():
            for font_file in font_dir.glob('*.ttf'):
                try:
                    fm.fontManager.addfont(str(font_file))
                except Exception:
                    pass
    _FONTS_REGISTERED = True


def _apply_font(font: Optional[str]) -> None:
    add_fonts()
    if font is not None:
        plt.rcParams['font.sans-serif'] = [font, 'DejaVu Sans', 'sans-serif']


def plot_series(data: Union[pd.Series, pd.DataFrame],
                fig_size: tuple = (15, 7),
                color_lightness: Optional[str] = None,
                font: str = 'Lato',
                y_label: Optional[str] = None,
                title: Optional[str] = None,
                subtitle: Optional[str] = None,
                title_font: Optional[Union[str, Dict[str, Any]]] = None,
                add_line: bool = False,
                line_color: Optional[int] = None,
                add_logo: bool = False,
                source: Optional[str] = None,
                source_font: Optional[Union[str, Dict[str, Any]]] = None
                ):
    """
    Creates a time series plot from a Series or DataFrame.
    """
    _apply_font(font)
    fig, ax = plt.subplots(figsize=fig_size)

    if color_lightness == 'dark':
        colors = ['#00588D', '#A81829', '#005F73', '#005F52', '#714C00', '#4C5900', '#78405F', '#674E1F', '#3F5661']
    elif color_lightness == 'light':
        colors = ['#5DA4DF', '#FF6B6C', '#25ADC2', '#4DAD9E', '#C89608', '#9DA521', '#C98CAC', '#B99966', '#89A2AE']
    else:
        colors = ['#006BA2', '#DB444B', '#3EBCD2', '#379A8B', '#EBB434', '#B4BA39', '#9A607F', '#D1B07C', '#758D99']

    clean_data = data.dropna(how='all') if isinstance(data, pd.DataFrame) else data.dropna()
    if isinstance(clean_data.index, pd.DatetimeIndex) and not clean_data.index.is_monotonic_increasing:
        clean_data = clean_data.sort_index()

    has_points = (not clean_data.empty) and (
        bool(clean_data.notna().any().any()) if isinstance(clean_data, pd.DataFrame) else bool(clean_data.notna().any())
    )
    if has_points:
        clean_data.plot(color=colors, linewidth=2, rot=0, ax=ax)

    ax.grid(which="major", axis='y', color='#758D99', alpha=0.6, zorder=1)
    ax.set_facecolor("whitesmoke")
    ax.spines[['top', 'right', 'left']].set_visible(False)

    if y_label is not None:
        ax.set_ylabel(y_label)
    ax.yaxis.tick_right()
    try:
        ax.ticklabel_format(style='plain', axis='y')
    except AttributeError:
        pass

    if has_points and (isinstance(data, pd.Series) or data.shape[1] <= 15):
        ncols = 5
        if isinstance(data, pd.Series) or data.shape[1] <= 5:
            height = 0.93
        elif data.shape[1] <= 10:
            height = 0.96
        else:
            height = 0.98
        if isinstance(data, pd.DataFrame) or data.name is not None:
            ax.legend(
                loc="upper right",
                ncol=ncols,
                bbox_to_anchor=(0.9, height),
                bbox_transform=fig.transFigure,
                facecolor='white',
                edgecolor='white'
            )
    elif ax.get_legend() is not None:
        ax.get_legend().set_visible(False)

    t_fd = _resolve_fontdict(title_font)
    s_fd = _resolve_fontdict(source_font)
    if title is not None and subtitle is None:
        ax.text(x=0.125, y=0.89, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
    elif title is not None and subtitle is not None:
        ax.text(x=0.125, y=0.93, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
        ax.text(x=0.125, y=.89, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)
    elif subtitle is not None:
        ax.text(x=0.125, y=.89, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)

    line_colors = ['black', '#758D99', '#006BA2', '#DB444B', '#3EBCD2', '#379A8B', '#EBB434', '#B4BA39', '#9A607F',
                   '#D1B07C', '#758D99']
    if add_line:
        lc = line_colors[line_color % len(line_colors)] if isinstance(line_color, int) else (line_color or line_colors[0])
        ax.plot([0.12, .9], [.98, .98], transform=fig.transFigure, clip_on=False, color=lc, linewidth=.6)

    if add_logo:
        _add_logo(fig, 0, -1)

    if source is not None:
        ax.text(x=0.135, y=0.05, s=f"Source: {source}", transform=fig.transFigure, ha='left', fontsize=10,
                alpha=.8, fontdict=s_fd)

    return fig, ax


def plot_bar(data: Union[pd.Series, pd.DataFrame],
             axis: str = 'vertical',
             fig_size: Union[tuple, str] = 'auto',
             color_lightness: Optional[str] = None,
             color: Optional[Union[int, str]] = None,
             font: Optional[str] = 'Lato',
             x_label: Optional[str] = None,
             y_label: Optional[str] = None,
             title: Optional[str] = None,
             subtitle: Optional[str] = None,
             title_font: Optional[Union[str, Dict[str, Any]]] = None,
             add_line: bool = False,
             line_color: Optional[int] = 0,
             add_logo: bool = False,
             source: Optional[str] = None,
             source_font: Optional[Union[str, Dict[str, Any]]] = None
             ):
    """
    Creates a bar plot from a Series or DataFrame.
    """
    plt.rcParams["font.family"] = "sans-serif"
    _apply_font(font)

    if fig_size == 'auto':
        if axis == 'vertical':
            width, height = max(4.0, float(data.shape[0])), data.shape[0] / 10 + 5
        else:
            width, height = 7, data.shape[0] / 4 + 3
        fig_size = (width, height)

    fig, ax = plt.subplots(figsize=fig_size)

    if color_lightness == 'dark':
        colors = ['#00588D', '#A81829', '#005F73', '#005F52', '#714C00', '#4C5900', '#78405F', '#674E1F', '#3F5661']
    elif color_lightness == 'light':
        colors = ['#5DA4DF', '#FF6B6C', '#25ADC2', '#4DAD9E', '#C89608', '#9DA521', '#C98CAC', '#B99966', '#89A2AE']
    elif color_lightness == 'medium':
        colors = ['#98DAFF', '#FFA39F', '#6FE4FB', '#86E5D4', '#FFCB4D', '#D7DB5A', '#FFC2E3', '#F2CF9A', '#BFD8E5']
    else:
        colors = ['#006BA2', '#DB444B', '#3EBCD2', '#379A8B', '#EBB434', '#B4BA39', '#9A607F', '#D1B07C', '#758D99']

    bar_color = colors[color % len(colors)] if isinstance(color, int) else (color if color is not None else colors[0])

    has_points = (not data.empty) and (
        bool(data.notna().any().any()) if isinstance(data, pd.DataFrame) else bool(data.notna().any())
    )
    if has_points:
        if axis == 'horizontal':
            data.plot(kind='barh', color=bar_color, legend=False, rot=0, ax=ax)
        else:
            data.plot(kind='bar', color=bar_color, legend=False, rot=0, ax=ax)

    ax.set_axisbelow(True)
    ax.set_facecolor("whitesmoke")
    if axis == 'horizontal':
        ax.grid(which="major", axis='x', color='#758D99', alpha=0.6)
    else:
        ax.grid(which="major", axis='y', color='#758D99', alpha=0.6)

    ax.spines[['top', 'right', 'left']].set_visible(False)

    if x_label is not None:
        ax.set_xlabel(x_label)
    ax.margins(x=0)

    if axis == 'vertical':
        ax.yaxis.tick_right()
        if y_label is not None:
            ax.set_ylabel(y_label)
        try:
            ax.ticklabel_format(style='plain', axis='y')
        except AttributeError:
            pass
        ax.tick_params(right=False)
    else:
        ax.yaxis.tick_left()
        if y_label is not None:
            ax.set_ylabel(y_label)
        ax.tick_params(left=False)
        ax.margins(y=0)

    line_colors = ['black', '#758D99', '#006BA2', '#DB444B', '#3EBCD2', '#379A8B', '#EBB434', '#B4BA39', '#9A607F',
                   '#D1B07C', '#758D99']
    if add_line:
        lc = line_colors[line_color % len(line_colors)] if isinstance(line_color, int) else (line_color or line_colors[0])
        ax.plot([0, 1], [1.05, 1.05], transform=ax.transAxes, clip_on=False, color=lc, linewidth=.6)

    t_fd = _resolve_fontdict(title_font)
    s_fd = _resolve_fontdict(source_font)
    if title is not None and subtitle is None:
        ax.set_title(str(title), loc='left', fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
    elif title is not None and subtitle is not None:
        ax.set_title(str(title), loc='left', pad=25, fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
        ax.text(x=0, y=1.01, s=str(subtitle), transform=ax.transAxes, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)
    elif subtitle is not None:
        ax.text(x=0, y=1.01, s=str(subtitle), transform=ax.transAxes, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)

    if add_logo:
        _add_logo(fig)

    if source is not None:
        ax.text(x=0, y=-0.2, s=f"Source: {source}", transform=ax.transAxes, ha='left', fontsize=10,
                alpha=.8, fontdict=s_fd)

    return fig, ax


def plot_table(data: pd.DataFrame,
               fig_size: Optional[tuple] = None,
               font: str = 'Lato',
               title: Optional[str] = None,
               subtitle: Optional[str] = None,
               title_font: Optional[Union[str, Dict[str, Any]]] = None,
               add_logo: bool = False,
               source: Optional[str] = None,
               source_font: Optional[Union[str, Dict[str, Any]]] = None
               ):
    """
    Creates a formatted table plot from a DataFrame (supporting SingleIndex and MultiIndex headers).
    """
    plt.rcParams["font.family"] = "sans-serif"
    _apply_font(font)

    idx_cols = []
    idx_headers = []
    if isinstance(data.index, pd.MultiIndex):
        for lvl_i in range(data.index.nlevels):
            lvl_name = data.index.names[lvl_i]
            idx_headers.append("" if lvl_name is None else str(lvl_name))
            idx_cols.append(pd.Series(data.index.get_level_values(lvl_i).to_numpy(), index=range(len(data))))
    else:
        lvl_name = data.index.name
        idx_headers.append("" if lvl_name is None else str(lvl_name))
        idx_cols.append(pd.Series(data.index.to_numpy(), index=range(len(data))))

    body_df = data.reset_index(drop=True).copy()
    work = pd.concat(idx_cols + [body_df], axis=1)
    if isinstance(data.columns, pd.MultiIndex):
        col_headers = [" / ".join(str(part) for part in c if str(part) != "") for c in data.columns]
    else:
        col_headers = [str(c) for c in data.columns]
    work.columns = idx_headers + col_headers
    work = work.iloc[::-1].copy()

    n_rows, n_disp_cols = work.shape[0], work.shape[1]

    if fig_size is None:
        fig_size = (max(4.0, n_disp_cols * 2.0), max(2.5, n_rows * 0.5 + 1.5))
    fig, ax = plt.subplots(figsize=fig_size)

    ax.set_xlim(0, n_disp_cols)
    ax.set_ylim(0, n_rows + 2)
    ax.set_axis_off()

    for col in range(n_disp_cols):
        for row in range(n_rows):
            ax.annotate(
                xy=(col + 0.5, row + 0.25),
                text=str(work.iloc[row, col]),
                ha='center'
            )

    for col in range(n_disp_cols):
        ax.annotate(
            xy=(col + 0.5, n_rows + 0.25),
            text=str(work.columns[col]),
            weight='bold',
            ha='center'
        )

    ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]], [n_rows + 1, n_rows + 1], lw=1.5, color='black', marker='', zorder=4)
    ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]], [n_rows, n_rows], lw=1, color='black', marker='', zorder=4)
    ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]], [0, 0], lw=1, color='black', marker='', zorder=4)
    for x in range(1, n_rows):
        ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]], [x, x], lw=0.5, color='gray', alpha=0.1, zorder=3, marker='')

    t_fd = _resolve_fontdict(title_font)
    s_fd = _resolve_fontdict(source_font)
    if title is not None and subtitle is None:
        ax.text(x=0.125, y=0.83, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=14, weight='bold', alpha=.8, fontdict=t_fd)
    elif title is not None and subtitle is not None:
        ax.text(x=0.125, y=0.9, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=14, weight='bold', alpha=.8, fontdict=t_fd)
        ax.text(x=0.125, y=.83, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=12, alpha=.8, fontdict=t_fd)
    elif subtitle is not None:
        ax.text(x=0.125, y=.83, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=12, alpha=.8, fontdict=t_fd)

    if add_logo:
        _add_logo(fig)

    if source is not None:
        ax.text(x=0.125, y=0.05, s=f"Source: {source}", transform=fig.transFigure, ha='left', fontsize=10,
                alpha=.8, fontdict=s_fd)

    return fig, ax


def plot_scatter(data: pd.DataFrame,
                 x: str,
                 y: str,
                 hue: Optional[str] = None,
                 fit: bool = False,
                 fit_method: str = 'linear',
                 fig_size: tuple = (15, 7),
                 font: str = 'Lato',
                 title: Optional[str] = None,
                 subtitle: Optional[str] = None,
                 title_font: Optional[Union[str, Dict[str, Any]]] = None,
                 add_line: bool = False,
                 line_color: Optional[int] = None,
                 add_logo: bool = False,
                 source: Optional[str] = None,
                 source_font: Optional[Union[str, Dict[str, Any]]] = None
                 ):
    """
    Creates a scatter plot from a DataFrame.
    """
    _apply_font(font)
    fig, ax = plt.subplots(figsize=fig_size)

    if fit:
        if fit_method == 'linear':
            sns.regplot(data=data, x=x, y=y, fit_reg=True, ax=ax,
                        scatter_kws={'color': '#006BA2'}, line_kws={'color': '#FF6B6C'})
        elif fit_method == 'logistic':
            sns.regplot(data=data, x=x, y=y, logistic=True, ax=ax,
                        scatter_kws={'color': '#006BA2'}, line_kws={'color': '#FF6B6C'})
        elif fit_method == 'lowess':
            sns.regplot(data=data, x=x, y=y, lowess=True, ax=ax,
                        scatter_kws={'color': '#006BA2'}, line_kws={'color': '#FF6B6C'})
        elif fit_method == 'robust':
            sns.regplot(data=data, x=x, y=y, robust=True, ax=ax,
                        scatter_kws={'color': '#006BA2'}, line_kws={'color': '#FF6B6C'})
    else:
        sns.scatterplot(data=data, x=x, y=y, hue=hue, legend=False, ax=ax)

    ax.grid(which="major", axis='x', color='#758D99', alpha=0.6, zorder=1)
    ax.set_facecolor("whitesmoke")
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.yaxis.tick_right()
    try:
        ax.ticklabel_format(style='plain', axis='y')
    except AttributeError:
        pass

    t_fd = _resolve_fontdict(title_font)
    s_fd = _resolve_fontdict(source_font)
    if title is not None and subtitle is None:
        ax.text(x=0.125, y=0.89, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
    elif title is not None and subtitle is not None:
        ax.text(x=0.125, y=0.93, s=str(title), transform=fig.transFigure, ha='left',
                fontsize=16, weight='bold', alpha=.8, fontdict=t_fd)
        ax.text(x=0.125, y=.89, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)
    elif subtitle is not None:
        ax.text(x=0.125, y=.89, s=str(subtitle), transform=fig.transFigure, ha='left',
                fontsize=14, alpha=.8, fontdict=t_fd)

    line_colors = ['black', '#758D99', '#006BA2', '#DB444B', '#3EBCD2', '#379A8B', '#EBB434', '#B4BA39', '#9A607F',
                   '#D1B07C', '#758D99']
    if add_line:
        lc = line_colors[line_color % len(line_colors)] if isinstance(line_color, int) else (line_color or line_colors[0])
        ax.plot([0.12, .9], [.98, .98], transform=fig.transFigure, clip_on=False, color=lc, linewidth=.6)

    if add_logo:
        _add_logo(fig, 0, -1)

    if source is not None:
        ax.text(x=0.135, y=0.05, s=f"Source: {source}", transform=fig.transFigure, ha='left', fontsize=10,
                alpha=.8, fontdict=s_fd)

    return fig, ax


def plot_heatmap(data: pd.DataFrame,
                 fig_size: Union[str, tuple] = 'auto',
                 font: str = 'Lato',
                 title: Optional[str] = None,
                 subtitle: Optional[str] = None,
                 title_font: Optional[Union[str, Dict[str, Any]]] = None,
                 x_label: Optional[str] = None,
                 y_label: Optional[str] = None,
                 add_logo: bool = False,
                 source: Optional[str] = None,
                 source_font: Optional[Union[str, Dict[str, Any]]] = None
                 ):
    """
    Creates a heatmap from a DataFrame.
    """
    _apply_font(font)

    if fig_size == 'auto':
        fig_size = (max(4.0, data.shape[1] * 1.8), max(4.0, data.shape[0] * 1.8))
    fig, ax = plt.subplots(figsize=fig_size)

    rounded = data.round(2)
    has_finite = bool(np.isfinite(rounded.to_numpy(dtype=float)).any()) if rounded.size > 0 else False
    hm_kw = {} if has_finite else {"vmin": -1.0, "vmax": 1.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sns.heatmap(rounded, cmap="vlag_r", center=0, cbar=False, annot=True, annot_kws={"fontsize": 12},
                    square=True, ax=ax, **hm_kw)

    t_fd = _resolve_fontdict(title_font)
    s_fd = _resolve_fontdict(source_font)
    if title is not None:
        ax.set_title(str(title), loc='left', weight='bold', pad=20, fontsize=18, fontdict=t_fd)
    if subtitle is not None:
        ax.text(x=0, y=-0.02, s=str(subtitle), ha='left', fontsize=15, alpha=.8, fontdict=t_fd, transform=ax.transAxes)

    if x_label is not None:
        ax.set_xlabel(x_label, weight='bold')
    if y_label is not None:
        ax.set_ylabel(y_label, weight='bold')

    if add_logo:
        _add_logo(fig, 0, -1)

    if source is not None:
        ax.text(x=0.135, y=0.05, s=f"Source: {source}", transform=fig.transFigure, ha='left', fontsize=10,
                alpha=.8, fontdict=s_fd)

    return fig, ax


def monthly_returns_heatmap(
        returns: Union[pd.Series, pd.DataFrame],
        series: Optional[str] = None,
        ret_type: str = 'log',
        logo: bool = True
):
    """
    Creates a heatmap of monthly and yearly compounded percentage returns (%).
    Unelapsed/missing months remain NaN rather than being displayed as 0.0%.
    """
    add_fonts()
    if isinstance(returns, pd.Series):
        col_name = series or (str(returns.name) if returns.name is not None else 'Returns')
        s_ret = returns.astype(float).copy()
    elif isinstance(returns, pd.DataFrame):
        if series is None:
            if returns.shape[1] == 1:
                col_name = str(returns.columns[0])
                s_ret = returns.iloc[:, 0].astype(float).copy()
            else:
                raise ValueError("Please provide `series` column name when `returns` has multiple columns.")
        else:
            col_name = series
            s_ret = returns[series].astype(float).copy()
    else:
        raise TypeError("returns must be a pandas Series or DataFrame.")

    if ret_type not in {'simple', 'log'}:
        raise ValueError("ret_type must be 'log' or 'simple'.")

    dt_idx = pd.to_datetime(s_ret.index)
    s_sorted = pd.Series(s_ret.to_numpy(dtype=float), index=dt_idx).sort_index()
    years = sorted(pd.unique(s_sorted.index.year)) if len(s_sorted) > 0 else [pd.Timestamp.now().year]
    month_abbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    if ret_type == 'simple':
        def _compound_simple(vals: pd.Series) -> float:
            v = vals.dropna().to_numpy(dtype=float)
            if len(v) == 0:
                return np.nan
            return float(np.prod(np.maximum(1.0 + v, 0.0)) - 1.0)

        ret_df = pd.DataFrame({
            "ret": s_sorted.to_numpy(dtype=float),
            "year": s_sorted.index.year,
            "month_num": s_sorted.index.month,
        })
        m_table = ret_df.pivot_table(index="year", columns="month_num", values="ret", aggfunc=_compound_simple, dropna=False)
        m_table = m_table.reindex(index=years, columns=list(range(1, 13)))
        m_table.columns = month_abbr
        m_table.columns.name, m_table.index.name = '', ''
        yearly = ret_df.groupby("year")["ret"].apply(_compound_simple).reindex(years)
        table = m_table * 100.0
        table['Year'] = yearly * 100.0
    else:
        def _sum_log(vals: pd.Series) -> float:
            v = vals.dropna().to_numpy(dtype=float)
            return float(np.sum(v)) if len(v) > 0 else np.nan

        ret_df = pd.DataFrame({
            "log_ret": s_sorted.to_numpy(dtype=float),
            "year": s_sorted.index.year,
            "month_num": s_sorted.index.month,
        })
        log_table = ret_df.pivot_table(index="year", columns="month_num", values="log_ret", aggfunc=_sum_log, dropna=False)
        log_table = log_table.reindex(index=years, columns=list(range(1, 13)))
        log_table.columns = month_abbr
        log_table.columns.name, log_table.index.name = '', ''
        yearly_log = ret_df.groupby("year")["log_ret"].apply(_sum_log).reindex(years)
        table = np.expm1(log_table) * 100.0
        table['Year'] = np.expm1(yearly_log) * 100.0

    table = table.round(decimals=2)

    fig, ax = plt.subplots(figsize=(15, max(4, len(table) * 1.2 + 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sns.heatmap(table, annot=True, cmap='RdYlGn', center=0, square=True, cbar=False, fmt='g', ax=ax)
    ax.tick_params(axis='y', rotation=0)

    if logo:
        _add_logo(fig)

    ax.set_title('Monthly Returns (%)', loc='left', weight='bold', pad=20, fontsize=14)
    ax.text(x=0, y=-0.05, s=f"{col_name.title()}", ha='left', fontsize=12, alpha=.8, transform=ax.transAxes)
    return fig, ax
