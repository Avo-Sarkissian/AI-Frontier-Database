"""
Speed vs Quality quadrant chart.
Divides models into 4 zones based on median speed and quality.
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.workload_mix import resolve_mix, fill_note, fill_hover, price_marks

from components.charts.constants import (
    plot_text,
    empty_figure,
    PROVIDER_COLORS, PROVIDER_SHAPES, DEFAULT_COLOR, DEFAULT_SHAPE,
    BG as _BG, GRID as _GRID, TICK as _TICK, AXIS as _AXIS, FONT as _FONT,
    dedupe_to_best_variant, base_model_name, BUBBLE_PRICE_REF, BUBBLE_PRICE_FLOOR, bubble_size, safe_corr,
    marker_outline, legend_below, CHART_MARGIN, spotlight_split, log_ticks, distinct_shapes,
    place_point_labels, family_label, legend_reference, size_note, NOTE_MARGIN_T, empty_state_figure,
    weights_symbol, row_is_open, rows_note,
)
from data.open_weights import weights_labels

_ZONE = "rgba(255,255,255,0.02)"


def _plottable(df: pd.DataFrame) -> pd.DataFrame:
    """The rows this chart draws: measured speed and scored. Every row, like
    Overview's price view: EFFORT "All variants" draws each tier, any other
    EFFORT has already chosen one per model upstream (pareto._plottable)."""
    sub = df[
        (df["speed"] > 0) &
        (df["quality"] > 0) &
        df["speed"].notna() &
        df["quality"].notna()
    ].copy()
    return sub


def _speed_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """The models nothing beats on both speed and score: walk from the fastest
    down, keeping a row only if it scores above every faster one. Quality
    descends within a speed tie so a dominated twin can never be kept
    (pareto._pareto_frontier, same rule mirrored)."""
    sub = _plottable(df).sort_values(["speed", "quality"], ascending=[False, False],
                                     kind="stable")
    keep, max_q = [], 0.0
    for idx, q in zip(sub.index, sub["quality"]):
        if q > max_q:
            keep.append(idx)
            max_q = float(q)
    return sub.loc[keep]


def build_quadrant(df: pd.DataFrame, full_df: pd.DataFrame | None = None,
                   basis=None, frontier_df: pd.DataFrame | None = None) -> go.Figure:
    """Speed vs Quality quadrant.

    ``full_df`` is the unfiltered catalogue. "Fast · Smart" reads as an absolute
    statement about a model, so the median crosshairs that decide which zone a
    model lands in must come from the whole market. Taken from the filtered
    frame, a provider filter moved the thresholds and flipped models between
    zones — the same model, the same numbers, the opposite verdict — and a
    quality-only filter moved the *speed* threshold.

    ``basis`` is the workload MIX the prices are at; the hover names it. The
    affordability bubbles keep their FIXED price reference whatever the mix, so
    at an agentic mix most bubbles sit near the large end — honest, and a moving
    reference would make size mean different things on different settings.

    ``frontier_df`` is the catalogue the speed frontier is computed on, at the
    effort tier on screen (static_helpers.frontier_reference). None = ``full_df``.
    Like the price view, a filter may hide a frontier point, never invent one.
    """
    basis = resolve_mix(basis)
    plot_df = _plottable(df)
    ref_df = plot_df if full_df is None else _plottable(full_df)
    # Families AA has scored but not timed yet (new releases, e.g. Gemini 4
    # Argon on 2026-09-30) cannot sit on a speed axis. Say so, rather than let
    # a top model silently drop out of the view.
    _scored = df[(df["quality"] > 0) & df["quality"].notna()]
    _untimed = (dedupe_to_best_variant(_scored.copy())["model"].nunique()
                - dedupe_to_best_variant(_scored[_scored["speed"] > 0].copy())["model"].nunique()
                if not _scored.empty else 0)

    if plot_df.empty:
        # NOT a bare go.Figure(): that serialises Plotly's LIGHT default template
        # (paper_bgcolor 'white'), and docs/app.js hands layout straight to
        # Plotly.react — so a bright white card landed in the middle of the dark
        # dashboard, under a caption still saying "Click any bubble for details".
        # Reachable from 24 of 32 providers at some MIN SCORE setting.
        return empty_state_figure("Speed vs. Intelligence", "No models match these filters",
                                  "Clear the search, widen PROVIDER, or lower MIN SCORE")
    if ref_df.empty:
        ref_df = plot_df

    med_speed   = ref_df["speed"].median()
    med_quality = ref_df["quality"].median()

    # Bubble size encodes affordability (cheaper = bigger) on a fixed price
    # reference. Normalising against the plotted frame's own max meant a model
    # grew or shrank whenever the user narrowed a filter, even though its price
    # had not changed.
    # Log-scaled: price spans decades, so a linear mapping put 53 of 95 models
    # within 0.43 px of each other while every model over $20 drew identically.
    plot_df["size"] = bubble_size(plot_df["price"], BUBBLE_PRICE_REF, invert=True,
                                  log=True, floor=BUBBLE_PRICE_FLOOR).values
    # The fixed scale stops at BUBBLE_PRICE_FLOOR. At a cheap mix (agentic: 25
    # of 96 families on 2026-10-27) everything below it draws at the same
    # maximum size, so models 10x apart in price look identical. Off the
    # default the subtitle names the mix and says how many share the cap,
    # rather than letting size imply a difference it cannot show.
    _priced = plot_df["price"].notna() & (plot_df["price"] > 0)
    _n_pinned = int((_priced & (plot_df["price"] <= BUBBLE_PRICE_FLOOR)).sum())
    # Off the default the note names the preset only ("agentic"): the full
    # basis is in the MIX control, and with it the subtitle ran ~450 px past
    # the card at 1366 px. It also moves to a second subtitle line there
    # (below), since the fill note leads the first.
    # At the default the size key is the note above the plot (size_note);
    # off it the subtitle adds how many bubbles share the capped maximum.
    _size_note = (
        ""
        if basis.is_default else
        f"size ∝ affordability at {basis.short.split()[0]} (log"
        + (f"; {_n_pinned} at ≤ ${BUBBLE_PRICE_FLOOR:g} share the max size"
           if _n_pinned > 1 else "")
        + ")"
    )
    _sub = "<span style='font-size:12px;color:#777777;font-weight:400'>"
    _keys = (_size_note + "  ·  shape = provider"
             + ("  ·  hollow = open" if row_is_open(plot_df).any() else ""))
    _two_lines = not basis.is_default

    # Correlation on log speed, matching the axis the reader is looking at.
    # (Correlation describes what is plotted, so it stays on plot_df.)
    _corr_r = safe_corr(np.log10(plot_df["speed"]), plot_df["quality"])
    _tickvals, _ticktext = log_ticks(
        ref_df["speed"].min(), ref_df["speed"].max(), fmt=lambda v: f"{v:g}"
    )

    fig = go.Figure()

    # Throughput spans ~9 to ~2200 tok/s but nearly every model sits under 400,
    # so on a linear axis two outliers stretched the scale and crushed the whole
    # catalogue into the leftmost fifth of the plot. Log spreads it out.
    # Axis bounds come from the full catalogue too, so a mark keeps the same
    # screen position — and the zone rectangles keep the same extent — however
    # the frame is filtered.
    x_min = ref_df["speed"].min() / 1.3
    x_max = ref_df["speed"].max() * 1.3
    y_max = ref_df["quality"].max() * 1.15
    lx0, lx1 = math.log10(x_min), math.log10(x_max)

    # Two coordinate systems on one log axis, and Plotly does not use the same
    # one for both. SHAPES (the zone rectangles and the median crosshair) take
    # raw data values and Plotly logs them itself; ANNOTATIONS and the axis
    # range take exponents. An earlier comment claimed the opposite for shapes,
    # so every zone and the speed-median line were drawn at x = 10^1.07..10^3.29
    # = 12..1940 read as 1.07..3.29 tok/s — off the left edge of the plot, on
    # every render. Only the captions, being annotations, ever showed.
    zones = [
        (x_min,     med_speed, med_quality, y_max,       "Slow · Smart"),
        (med_speed, x_max,     med_quality, y_max,       "Fast · Smart"),
        (x_min,     med_speed, 0,           med_quality, "Slow · Weak"),
        (med_speed, x_max,     0,           med_quality, "Fast · Weak"),
    ]

    for x0, x1, y0, y1, _label in zones:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                      fillcolor=_ZONE, line=dict(width=0), layer="below")

    # Median crosshairs. add_vline is a shape, so it takes the raw median.
    fig.add_hline(y=med_quality, line=dict(color="rgba(255,255,255,0.12)", width=1, dash="dot"))
    fig.add_vline(x=med_speed,   line=dict(color="rgba(255,255,255,0.12)", width=1, dash="dot"))

    # Every provider gets its own series, colour and shape, as on the price
    # view (constants.spotlight_split, name_all). Shapes come from the
    # unfiltered legend so a filter never changes a lab's shape.
    ref_legend = legend_reference(df if full_df is None else full_df)
    plot_df, providers = spotlight_split(plot_df, order_df=ref_legend, name_all=True)
    shapes = distinct_shapes(spotlight_split(ref_legend, name_all=True)[1]
                             if ref_legend is not None and not ref_legend.empty
                             else providers)
    for provider in providers:
        # Name order, so the trace is the same whatever order the rows came in:
        # the family dedupe used to impose one, and every tier is drawn now.
        pdf = plot_df[plot_df["display_provider"] == provider].sort_values(
            "model", kind="mergesort")
        color  = PROVIDER_COLORS.get(provider, DEFAULT_COLOR)
        symbol = shapes.get(provider, DEFAULT_SHAPE)

        latency_str = pdf["latency"].apply(
            lambda l: f"{l:.2f}s" if pd.notna(l) and l > 0 else "N/A"
        )

        hover = (
            "<b>%{customdata[0]}</b><br>"
            "Provider: %{customdata[1]}<br>"
            "Intelligence: %{y:.1f}<br>"
            "Speed: %{x:.0f} tok/s<br>"
            "Price: %{customdata[2]}/M tokens  ·  " + basis.short + "<br>"
            "Rates: %{customdata[4]}<br>"
            "Latency (TTFT): %{customdata[3]}<br>"
            "Weights: %{customdata[7]}<br>"
            "<extra></extra>"
        )

        # [5] and [6] are the RAW model and provider: the click handler
        # looks the row up by them. [0] and [1] are escaped for the hover
        # text, so a name containing & or < never matched its own row.
        # [7] open or closed weights and the flag's source.
        customdata = pd.Series(list(zip(
            pdf["model"].map(plot_text), pdf["provider"].map(plot_text),
            price_marks(pdf), latency_str,
            [r + h for r, h in zip(_rate_pair(pdf), fill_hover(pdf))],
            pdf["model"].astype(str), pdf["provider"].astype(str),
            weights_labels(pdf))), index=pdf.index)
        # HOLLOW = open weights, filled = closed (data/open_weights.py); one
        # trace each, closed first so the legend swatch is the filled form.
        is_open = row_is_open(pdf)
        shown = False
        for o_flag in (False, True):
            part = pdf[is_open == o_flag]
            if part.empty:
                continue
            fig.add_trace(go.Scatter(
                x=part["speed"],
                y=part["quality"],
                mode="markers",
                name=provider,
                legendgroup=provider,
                showlegend=not shown,
                marker=dict(
                    color=color,
                    symbol=weights_symbol(symbol, o_flag),
                    size=part["size"],
                    opacity=1.0 if o_flag else 0.8,
                    line=dict(width=1.6, color=color) if o_flag else marker_outline(),
                ),
                customdata=customdata.loc[part.index].tolist(),
                hovertemplate=hover,
            ))
            shown = True

    # The frontier, as on Price and Cost / task: the page's headline line,
    # here running from the smartest model down to the fastest. Membership
    # comes from the whole market at the tier on screen, then is intersected
    # with what is drawn.
    front = _speed_frontier(ref_df if frontier_df is None else frontier_df)
    pareto_df = plot_df[plot_df["model"].isin(set(front["model"]))].sort_values(
        ["speed", "quality"], ascending=[True, False], kind="stable")
    if not pareto_df.empty:
        fig.add_trace(go.Scatter(
            x=pareto_df["speed"], y=pareto_df["quality"], mode="lines",
            name="Pareto Frontier",
            line=dict(color="rgba(0,212,255,0.85)", width=1.8, dash="dot"),
            hoverinfo="skip", showlegend=True, legendrank=1,
        ))

    # Zone captions pinned to the outer corner of each quadrant. Centring them
    # put "Slow · Smart" and "Slow · Weak" straight through the dense low-speed
    # cluster and over the y-axis title.
    # Annotations are the exponent-space sink, so the caption x is placed
    # between the logged edges.
    annotations = []
    for x0, x1, y0, y1, label in zones:
        outer_left = x0 == x_min
        ax0, ax1 = math.log10(x0), math.log10(x1)
        annotations.append(dict(
            x=ax0 + (ax1 - ax0) * (0.04 if outer_left else 0.96),
            y=y0 + (y1 - y0) * (0.94 if y1 == y_max else 0.08),
            text=label,
            showarrow=False,
            xanchor="left" if outer_left else "right",
            font=dict(color="rgba(255,255,255,0.3)", size=12, family=_FONT),
            xref="x", yref="y",
        ))

    # The note above the plot (constants.size_note): bubble size first —
    # here it is affordability, not speed as on the other two X AXIS views,
    # because speed is already the x axis — then the correlation. Same place,
    # same words as Price and Cost / task.
    annotations.append(size_note(
        "size = affordability (larger = cheaper, log)",
        [f"r = {_corr_r:.2f}  (log speed vs quality)" if _corr_r is not None else ""]))

    # Label the frontier, as the price view does: cyan offset plates that never
    # cover a mark or another label (constants.place_point_labels), placed
    # best-first so the top of the market is never the one dropped. One label
    # per family: with every effort tier drawn, two tiers can both qualify.
    candidates = pareto_df.sort_values(["quality", "model"], ascending=[False, True],
                                       kind="mergesort")
    candidates = candidates[~candidates["model"].map(family_label).duplicated()]
    markers = list(zip(plot_df["speed"], plot_df["quality"], plot_df["size"]))
    annotations += place_point_labels(
        [(r["speed"], r["quality"], family_label(r["model"]), r["size"])
         for _, r in candidates.iterrows()],
        markers, (lx0, lx1), (0, y_max), x_log=True,
        color="rgba(0,212,255,0.95)", max_labels=max(8, len(candidates)))

    fig.update_layout(
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(family=_FONT, color="#999999", size=12),
        title=dict(
            text=(
                "Speed vs. Intelligence  " + _sub
                + (fill_note(plot_df, basis)
                   + rows_note(len(plot_df), len(df))
                   + (", one per model family"
                      if plot_df["model"].map(base_model_name).is_unique else "")
                   + f" from {len(providers)} labs"
                   + (f"  ·  {_untimed} without a measured speed not shown"
                      if _untimed else "")).removeprefix("  ·  ")
                + ("</span><br>" + _sub if _two_lines else "")
                + _keys
                + "</span>"
            ),
            font=dict(size=15, color="#f2f2f2", family=_FONT, weight=600),
            x=0.0, xanchor="left",
            pad=dict(l=20, t=16),
        ),
        xaxis=dict(
            title=dict(text="Speed  (tokens / second, log scale)",
                       font=dict(color=_AXIS, size=12), standoff=12),
            type="log",
            tickmode="array" if _tickvals else "auto",
            tickvals=_tickvals or None,
            ticktext=_ticktext or None,
            gridcolor=_GRID, zerolinecolor="rgba(255,255,255,0.06)", zerolinewidth=1,
            tickfont=dict(color=_TICK, size=11, family=_FONT),
            showgrid=True, showline=False, ticks="",
            range=[lx0, lx1],
        ),
        yaxis=dict(
            title=dict(text="AA Intelligence Index", font=dict(color=_AXIS, size=12), standoff=12),
            gridcolor=_GRID, zerolinecolor="rgba(255,255,255,0.06)", zerolinewidth=1,
            tickfont=dict(color=_TICK, size=11, family=_FONT),
            showgrid=True, showline=False, ticks="",
            range=[0, y_max],
        ),
        legend=legend_below(),
        margin={**CHART_MARGIN, "t": NOTE_MARGIN_T + (18 if _two_lines else 0)},
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#161616", bordercolor="rgba(255,255,255,0.1)",
            font=dict(color="#f2f2f2", size=12, family=_FONT), namelength=-1,
        ),
        annotations=annotations,
    )

    return fig


def _rate_pair(df) -> list[str]:
    """"$5.00 in · $25.00 out" per row, or "—" where the sides aren't known."""
    import pandas as _pd

    def _fmt(v):
        return f"${v:,.2f}" if _pd.notna(v) and v > 0 else None

    # A frame without the columns must still yield one entry per row: zip()
    # against [] silently emptied the hover data (pareto._rate_pair, same fix).
    missing = _pd.Series(float("nan"), index=df.index)
    out = []
    for pin, pout in zip(df.get("price_in", missing), df.get("price_out", missing)):
        a, b = _fmt(pin), _fmt(pout)
        out.append(f"{a} in  ·  {b} out" if a and b else "—")
    return out
