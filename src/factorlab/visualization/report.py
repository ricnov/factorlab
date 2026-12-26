"""
A small builder for self-contained HTML reports.

One file, no external assets: charts are embedded as PNG images and tables are plain HTML,
so the report opens from disk, from an e-mail attachment or from a CI artefact.

>>> report = HtmlReport("Daily signal report", subtitle="As of 2026-12-11")
>>> report.heading("What is new")
>>> report.status_list([("new", "momentum now passes the multiple-testing check")])
>>> report.table(evidence, formats={"t_stat": "{:+.2f}"})
>>> report.figure(fig, caption="Evidence for each factor")
>>> report.save("reports/latest.html")
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["HtmlReport"]

Format = Union[str, Callable[[Any], str]]

#: Status words shown next to an item. The word carries the meaning; the colour only repeats it.
_STATUS_WORDS = {"new": "New", "watch": "Watch", "warning": "Warning", "info": "Note", "good": "OK"}

_CSS = """
:root { --ink: #191919; --muted: #666666; --line: #e6e6e6; --wash: #f6f7f9; --accent: #1b64be; }
* { box-sizing: border-box; }
body { margin: 0; background: #ffffff; color: var(--ink);
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 28px 24px 56px; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 36px 0 10px; padding-top: 18px; border-top: 1px solid var(--line); }
h3 { font-size: 15px; margin: 22px 0 6px; }
p { margin: 8px 0; max-width: 78ch; }
.subtitle, .caption, .note { color: var(--muted); }
.caption { font-size: 13px; margin: 4px 0 0; }
.note { font-size: 13px; }
ul.status { list-style: none; padding: 0; margin: 10px 0; }
ul.status li { display: flex; gap: 10px; align-items: baseline; padding: 7px 0; border-bottom: 1px solid var(--line); }
ul.status li:last-child { border-bottom: 0; }
.tag { flex: 0 0 76px; font-size: 11px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
       text-align: center; padding: 2px 0; border-radius: 4px; border: 1px solid var(--line); color: var(--muted); }
.tag.new { color: #ffffff; background: var(--accent); border-color: var(--accent); }
.tag.watch { color: #6b4a00; background: #fdf0cf; border-color: #f2d58a; }
.tag.warning { color: #8f1d1e; background: #fbe3e3; border-color: #f0b4b4; }
.tag.good { color: #0b5d17; background: #e2f4e5; border-color: #b4dfba; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 14px 0; }
.kpi { background: var(--wash); border-radius: 8px; padding: 12px 14px; }
.kpi .label { font-size: 12px; color: var(--muted); }
.kpi .value { font-size: 22px; font-weight: 650; line-height: 1.25; }
.kpi .detail { font-size: 12px; color: var(--muted); }
.table-wrap { overflow-x: auto; margin: 10px 0; }
table { border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
thead th { text-align: right; font-weight: 600; color: var(--muted); border-bottom: 1px solid #c4c4c4; }
thead th.text, tbody th, td.text { text-align: left; }
td.long { white-space: normal; min-width: 18em; }
tbody th { font-weight: 600; }
td { text-align: right; }
figure { margin: 16px 0 6px; }
figure img { max-width: 100%; height: auto; display: block; }
details { margin: 10px 0; }
summary { cursor: pointer; color: var(--accent); }
footer { margin-top: 44px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted); }
"""


def _text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _format_cell(value: Any, fmt: Optional[Format]) -> Tuple[str, bool]:
    """Returns the cell text and whether it is text (left-aligned) rather than a number."""
    if (
        value is None
        or value is pd.NA
        or value is pd.NaT
        or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
    ):
        return "", False
    if isinstance(value, (bool, np.bool_)):
        return ("Yes" if value else "No"), True
    if callable(fmt):
        return str(fmt(value)), not isinstance(value, (int, float, np.integer, np.floating))
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        stamp = pd.Timestamp(value)
        return (fmt.format(stamp) if fmt else stamp.strftime("%Y-%m-%d")), True
    if isinstance(value, (int, np.integer)):
        return (fmt.format(value) if fmt else f"{int(value):,}"), False
    if isinstance(value, (float, np.floating)):
        return (fmt.format(value) if fmt else f"{float(value):,.3f}"), False
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value), True
    return (fmt.format(value) if fmt else str(value)), True


class HtmlReport:
    """
    Collects headings, text, status lists, key figures, tables and Matplotlib figures, and
    writes them as one HTML file.

    Every piece of text is escaped, so ticker names or notes cannot break the page.
    """

    def __init__(self, title: str, subtitle: Optional[str] = None, footer: Optional[str] = None):
        self.title = str(title)
        self.subtitle = subtitle
        self.footer = footer
        self._parts: List[str] = []

    # ----------------------------------------------------------------- text
    def heading(self, text: str, level: int = 2) -> "HtmlReport":
        if level not in (2, 3):
            raise ValueError("level must be 2 or 3 (the title is the only level-1 heading).")
        self._parts.append(f"<h{level}>{_text(text)}</h{level}>")
        return self

    def paragraph(self, text: str, muted: bool = False) -> "HtmlReport":
        cls = ' class="note"' if muted else ""
        self._parts.append(f"<p{cls}>{_text(text)}</p>")
        return self

    def status_list(self, items: Iterable[Tuple[str, str]]) -> "HtmlReport":
        """A list of ``(status, text)`` rows; status is one of new, watch, warning, info, good."""
        rows = []
        for status, text in items:
            if status not in _STATUS_WORDS:
                raise ValueError(f"Unknown status '{status}'. Use one of {sorted(_STATUS_WORDS)}.")
            rows.append(f'<li><span class="tag {status}">{_STATUS_WORDS[status]}</span><span>{_text(text)}</span></li>')
        if rows:
            self._parts.append('<ul class="status">' + "".join(rows) + "</ul>")
        return self

    def key_figures(self, figures: Sequence[Tuple[str, str, Optional[str]]]) -> "HtmlReport":
        """A row of tiles, each ``(label, value, detail)``."""
        tiles = []
        for label, value, detail in figures:
            extra = f'<div class="detail">{_text(detail)}</div>' if detail else ""
            tiles.append(f'<div class="kpi"><div class="label">{_text(label)}</div><div class="value">{_text(value)}</div>{extra}</div>')
        if tiles:
            self._parts.append('<div class="kpis">' + "".join(tiles) + "</div>")
        return self

    # --------------------------------------------------------------- tables
    def table(
        self,
        data: pd.DataFrame,
        formats: Optional[Mapping[str, Format]] = None,
        rename: Optional[Mapping[str, str]] = None,
        caption: Optional[str] = None,
        index: bool = True,
        index_label: Optional[str] = None,
        max_rows: Optional[int] = None,
        collapsed: Optional[str] = None,
    ) -> "HtmlReport":
        """
        Adds a table.

        Parameters
        ----------
        formats : mapping, optional
            Column name to a format string (``"{:+.2f}"``) or a function of the value.
        rename : mapping, optional
            Column name to the header shown.
        index, index_label
            Whether to show the index as the first column, and its header (default: the index name).
        max_rows : int, optional
            Keep only the first rows; the caption then says how many were left out.
        collapsed : str, optional
            Put the table behind a "show" link with this label.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("table needs a DataFrame.")
        formats, rename = dict(formats or {}), dict(rename or {})
        shown = data if max_rows is None else data.head(int(max_rows))
        columns = list(shown.columns)
        cells = {col: [_format_cell(value, formats.get(col)) for value in shown[col].tolist()] for col in columns}
        is_text = {col: any(text for _, text in cells[col]) for col in columns}

        head = []
        if index:
            head.append(f'<th class="text">{_text(index_label if index_label is not None else (shown.index.name or ""))}</th>')
        for col in columns:
            cls = ' class="text"' if is_text[col] else ""
            head.append(f"<th{cls}>{_text(rename.get(col, col))}</th>")
        body = []
        for i, label in enumerate(shown.index):
            row = [f"<th>{_text(_format_cell(label, None)[0])}</th>"] if index else []
            for col in columns:
                cls = ""
                if is_text[col]:
                    cls = ' class="text long"' if len(cells[col][i][0]) > 40 else ' class="text"'
                row.append(f"<td{cls}>{_text(cells[col][i][0])}</td>")
            body.append("<tr>" + "".join(row) + "</tr>")
        block = '<div class="table-wrap"><table><thead><tr>' + "".join(head) + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
        left_out = len(data) - len(shown)
        notes = [caption] if caption else []
        if left_out > 0:
            notes.append(f"{left_out:,} more rows not shown.")
        if notes:
            block += f'<p class="caption">{_text(" ".join(notes))}</p>'
        if collapsed:
            block = f"<details><summary>{_text(collapsed)}</summary>{block}</details>"
        self._parts.append(block)
        return self

    # -------------------------------------------------------------- figures
    def figure(self, fig, caption: Optional[str] = None, alt: Optional[str] = None, dpi: int = 144, close: bool = True) -> "HtmlReport":
        """Embeds a Matplotlib figure as a PNG. ``alt`` (or the caption) is the text alternative."""
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
        if close:
            import matplotlib.pyplot as plt

            plt.close(fig)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        description = alt or caption or "Chart"
        block = f'<figure><img alt="{_text(description)}" src="data:image/png;base64,{encoded}">'
        if caption:
            block += f'<figcaption class="caption">{_text(caption)}</figcaption>'
        self._parts.append(block + "</figure>")
        return self

    # --------------------------------------------------------------- output
    def to_html(self) -> str:
        subtitle = f'<p class="subtitle">{_text(self.subtitle)}</p>' if self.subtitle else ""
        footer = f"<footer>{_text(self.footer)}</footer>" if self.footer else ""
        return (
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_text(self.title)}</title><style>{_CSS}</style></head>\n"
            f"<body><main><h1>{_text(self.title)}</h1>{subtitle}\n" + "\n".join(self._parts) + f"\n{footer}</main></body></html>\n"
        )

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_html(), encoding="utf-8")
        return target
