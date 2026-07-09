"""Hand-rolled HTML/SVG chart builders for the admin portal.

Every function returns an HTML string (no JS — pure CSS/SVG animations), so the
charts render identically regardless of the Streamlit theme and animate on every
rerun. Poloclub-inspired: white canvas, hairline axes, ink text, one accent per
series.
"""
from __future__ import annotations

import math

INK = "#0F172A"
MUTED = "#64748B"
MUTED2 = "#94A3B8"
LINE = "#E2E8F0"
SOFT = "#F8FAFC"


# --------------------------------------------------------------------------- #
# shared css (injected once by core.inject_css via CHART_CSS)
# --------------------------------------------------------------------------- #
CHART_CSS = """
  .achart { font-family: inherit; }
  .abar { margin: 8px 0; }
  .abar .lab { display:flex; justify-content:space-between; font-size:.78rem; color:#334155;
               margin-bottom:3px; }
  .abar .lab .val { color:#64748B; font-variant-numeric: tabular-nums; }
  .abar .track { height:10px; background:#F1F5F9; border-radius:6px; overflow:hidden;
                 border:1px solid #E8EEF5; position:relative; }
  .abar .fillx { height:100%; border-radius:6px; transform-origin:left center;
                 transform:scaleX(0); animation:agrow .9s cubic-bezier(.2,.8,.2,1) forwards; }
  @keyframes agrow { to { transform:scaleX(1); } }
  .abar .gate { position:absolute; top:-3px; bottom:-3px; width:2px; background:#0F172A;
                opacity:.55; border-radius:2px; }

  .acols { display:flex; align-items:flex-end; gap:10px; height:150px; padding:6px 2px 0; }
  .acols .c { flex:1; display:flex; flex-direction:column; align-items:center; gap:6px;
              min-width:0; height:100%; justify-content:flex-end; }
  .acols .stick { width:100%; max-width:46px; border-radius:6px 6px 3px 3px;
                  transform-origin:bottom center; transform:scaleY(0);
                  animation:acol .8s cubic-bezier(.2,.8,.2,1) forwards; }
  @keyframes acol { to { transform:scaleY(1); } }
  .acols .cl { font-size:.66rem; color:#64748B; text-align:center; white-space:nowrap;
               overflow:hidden; text-overflow:ellipsis; max-width:76px; }
  .acols .cv { font-size:.7rem; font-weight:700; color:#0F172A; font-variant-numeric:tabular-nums; }

  .aline path.ser { fill:none; stroke-width:2.2; stroke-linecap:round; stroke-linejoin:round;
                    stroke-dasharray:2400; stroke-dashoffset:2400; animation:adraw 1.6s ease forwards; }
  .aline path.fillser { opacity:0; animation:afade .8s ease .8s forwards; }
  @keyframes adraw { to { stroke-dashoffset:0; } }
  @keyframes afade { to { opacity:1; } }
  .aline text { font-size:9.5px; fill:#94A3B8; }
  .aline .gl { stroke:#EEF2F7; stroke-width:1; }
  .alegend { display:flex; gap:14px; flex-wrap:wrap; margin:4px 2px 2px; }
  .alegend .li { display:flex; gap:6px; align-items:center; font-size:.72rem; color:#475569; }
  .alegend .sw { width:14px; height:3px; border-radius:2px; }

  .aheat { display:grid; gap:4px; }
  .aheat .hcell { border-radius:6px; display:flex; align-items:center; justify-content:center;
                  font-size:.72rem; font-weight:600; height:40px; opacity:0;
                  animation:afade .5s ease forwards; }
  .aheat .hlab { font-size:.68rem; color:#64748B; display:flex; align-items:center;
                 white-space:nowrap; overflow:hidden; }

  .agauge { display:inline-flex; flex-direction:column; align-items:center; gap:2px; }
  .agauge svg circle.arc { stroke-linecap:round; transform:rotate(-90deg); transform-origin:center;
                           animation:agarc 1.2s cubic-bezier(.2,.8,.2,1) forwards; }
  @keyframes agarc { from { stroke-dashoffset: var(--full); } }
  .agauge .gv { font-size:1.05rem; font-weight:800; color:#0F172A; margin-top:-46px; }
  .agauge .gk { font-size:.66rem; color:#64748B; margin-top:30px; text-transform:uppercase;
                letter-spacing:.06em; }

  .aspark { display:inline-block; vertical-align:middle; }
"""


def _fmt(v: float, digits: int = 2) -> str:
    if v is None:
        return "—"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.{digits}f}".rstrip("0").rstrip(".") or "0"


# --------------------------------------------------------------------------- #
# horizontal animated bars
# --------------------------------------------------------------------------- #
def hbars(items: list[tuple], vmax: float | None = None, gate: float | None = None,
          value_fmt=lambda v: _fmt(v), height_px: int | None = None) -> str:
    """items: [(label, value, color)]. Optional vertical `gate` marker (same units)."""
    if not items:
        return '<div style="color:#94A3B8;font-size:.8rem">No data.</div>'
    mx = vmax if vmax is not None else max((v for _, v, _ in items if v is not None), default=1) or 1
    rows = ""
    for i, (lab, v, col) in enumerate(items):
        w = 0 if v is None else max(0.0, min(1.0, v / mx)) * 100
        gate_html = ""
        if gate is not None:
            gpos = max(0.0, min(1.0, gate / mx)) * 100
            gate_html = f'<div class="gate" style="left:{gpos:.1f}%"></div>'
        rows += (
            f'<div class="abar"><div class="lab"><span>{lab}</span>'
            f'<span class="val">{value_fmt(v) if v is not None else "—"}</span></div>'
            f'<div class="track">{gate_html}'
            f'<div class="fillx" style="width:{w:.1f}%;background:linear-gradient(90deg,{col}99,{col});'
            f'animation-delay:{i * 60}ms"></div></div></div>')
    return f'<div class="achart">{rows}</div>'


# --------------------------------------------------------------------------- #
# vertical animated columns
# --------------------------------------------------------------------------- #
def columns(items: list[tuple], vmax: float | None = None,
            value_fmt=lambda v: _fmt(v)) -> str:
    """items: [(label, value, color)] rendered as animated columns."""
    if not items:
        return '<div style="color:#94A3B8;font-size:.8rem">No data.</div>'
    mx = vmax if vmax is not None else max((v for _, v, _ in items), default=1) or 1
    cells = ""
    for i, (lab, v, col) in enumerate(items):
        h = max(2.0, min(1.0, (v or 0) / mx) * 100)
        cells += (
            f'<div class="c"><div class="cv">{value_fmt(v)}</div>'
            f'<div class="stick" style="height:{h:.1f}%;background:linear-gradient(180deg,{col},{col}99);'
            f'animation-delay:{i * 70}ms"></div><div class="cl" title="{lab}">{lab}</div></div>')
    return f'<div class="achart acols">{cells}</div>'


# --------------------------------------------------------------------------- #
# multi-series SVG line chart
# --------------------------------------------------------------------------- #
def linechart(series: list[tuple], x_labels: list, height: int = 210,
              y_min: float | None = None, y_max: float | None = None,
              y_fmt=lambda v: _fmt(v), fill_first: bool = False) -> str:
    """series: [(name, color, [values])], one value per x_label."""
    if not series or not x_labels:
        return '<div style="color:#94A3B8;font-size:.8rem">No data.</div>'
    W, H, padl, padr, padt, padb = 640, height, 44, 10, 10, 22
    allv = [v for _, _, vals in series for v in vals if v is not None]
    lo = y_min if y_min is not None else min(allv)
    hi = y_max if y_max is not None else max(allv)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    span = hi - lo
    lo -= span * 0.04
    hi += span * 0.04

    def X(i):
        return padl + (W - padl - padr) * (i / max(1, len(x_labels) - 1))

    def Y(v):
        return padt + (H - padt - padb) * (1 - (v - lo) / (hi - lo))

    grid, labels = "", ""
    for k in range(5):
        gy = padt + (H - padt - padb) * k / 4
        gv = hi - (hi - lo) * k / 4
        grid += f'<line class="gl" x1="{padl}" y1="{gy:.1f}" x2="{W - padr}" y2="{gy:.1f}"/>'
        labels += f'<text x="{padl - 6}" y="{gy + 3:.1f}" text-anchor="end">{y_fmt(gv)}</text>'
    step = max(1, len(x_labels) // 8)
    for i in range(0, len(x_labels), step):
        labels += f'<text x="{X(i):.1f}" y="{H - 6}" text-anchor="middle">{x_labels[i]}</text>'

    paths, dots, legend = "", "", ""
    for si, (name, col, vals) in enumerate(series):
        pts = [(X(i), Y(v)) for i, v in enumerate(vals) if v is not None]
        if not pts:
            continue
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if fill_first and si == 0:
            area = d + f" L{pts[-1][0]:.1f},{H - padb} L{pts[0][0]:.1f},{H - padb} Z"
            paths += f'<path class="fillser" d="{area}" fill="{col}14" stroke="none"/>'
        paths += f'<path class="ser" d="{d}" stroke="{col}" style="animation-delay:{si * 180}ms"/>'
        lx, ly = pts[-1]
        dots += (f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.4" fill="{col}">'
                 f'<title>{name}: {y_fmt(vals[-1])}</title></circle>')
        legend += (f'<span class="li"><span class="sw" style="background:{col}"></span>'
                   f'{name} <b style="color:#0F172A">{y_fmt([v for v in vals if v is not None][-1])}</b></span>')
    return (f'<div class="achart aline"><div class="alegend">{legend}</div>'
            f'<svg viewBox="0 0 {W} {H}" width="100%" preserveAspectRatio="none" '
            f'style="aspect-ratio:{W}/{H}">{grid}{labels}{paths}{dots}</svg></div>')


# --------------------------------------------------------------------------- #
# matrix heatmap (e.g. per-case class probabilities, confusion matrix)
# --------------------------------------------------------------------------- #
def heatmap(row_labels: list[str], col_labels: list[str], matrix: list[list[float]],
            color: str = "#7C3AED", value_fmt=lambda v: f"{v:.2f}") -> str:
    mx = max((v for row in matrix for v in row), default=1) or 1
    n = len(col_labels)
    head = '<div class="hlab"></div>' + "".join(
        f'<div class="hlab" style="justify-content:center">{c}</div>' for c in col_labels)
    cells = ""
    for ri, (rl, row) in enumerate(zip(row_labels, matrix)):
        cells += f'<div class="hlab" title="{rl}">{rl}</div>'
        for ci, v in enumerate(row):
            a = 0.06 + 0.94 * (v / mx)
            txt = "#FFFFFF" if a > 0.55 else "#334155"
            cells += (f'<div class="hcell" style="background:{color};opacity:0;color:{txt};'
                      f'animation-delay:{(ri * n + ci) * 30}ms;'
                      f'--o:{a:.2f};animation-name:aheatin;animation-duration:.5s;'
                      f'animation-fill-mode:forwards" '
                      f'title="{rl} → {col_labels[ci]}: {value_fmt(v)}">'
                      f'<span>{value_fmt(v)}</span></div>')
    # per-cell opacity needs its own keyframe target
    style = "<style>@keyframes aheatin{to{opacity:var(--o)}}</style>"
    return (f'{style}<div class="achart aheat" '
            f'style="grid-template-columns:110px repeat({n},1fr)">{head}{cells}</div>')


# --------------------------------------------------------------------------- #
# radial gauge
# --------------------------------------------------------------------------- #
def gauge(value: float, label: str, color: str, vmax: float = 1.0,
          value_fmt=lambda v: f"{v:.2f}") -> str:
    frac = max(0.0, min(1.0, (value or 0) / vmax))
    r, sw = 34, 8
    full = 2 * math.pi * r
    off = full * (1 - frac)
    return (
        f'<div class="agauge"><svg width="88" height="88" viewBox="0 0 88 88">'
        f'<circle cx="44" cy="44" r="{r}" fill="none" stroke="#EEF2F7" stroke-width="{sw}"/>'
        f'<circle class="arc" cx="44" cy="44" r="{r}" fill="none" stroke="{color}" stroke-width="{sw}"'
        f' stroke-dasharray="{full:.1f}" stroke-dashoffset="{off:.1f}" style="--full:{full:.1f}"/>'
        f'</svg><div class="gv">{value_fmt(value)}</div><div class="gk">{label}</div></div>')


def gauges(items: list[tuple]) -> str:
    """items: [(value, label, color)] — a row of gauges."""
    inner = "".join(gauge(v, l, c) for v, l, c in items)
    return f'<div style="display:flex;gap:26px;flex-wrap:wrap;justify-content:space-around">{inner}</div>'


# --------------------------------------------------------------------------- #
# tiny sparkline for tables/tiles
# --------------------------------------------------------------------------- #
def sparkline(vals: list[float], color: str = "#7C3AED", w: int = 90, h: int = 26) -> str:
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    pts = " ".join(f"{i / max(1, len(vals) - 1) * w:.1f},"
                   f"{h - 3 - (v - lo) / span * (h - 6):.1f}" for i, v in enumerate(vals))
    return (f'<svg class="aspark" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


# --------------------------------------------------------------------------- #
# light html table (replaces st.dataframe, which follows the dark app theme)
# --------------------------------------------------------------------------- #
def table(headers: list[str], rows: list[list], align=None) -> str:
    align = align or ["left"] * len(headers)
    th = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, align))
    trs = ""
    for r in rows:
        tds = "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(r, align))
        trs += f"<tr>{tds}</tr>"
    return (f'<div class="atablewrap"><table class="atable">'
            f"<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>")
