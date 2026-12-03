"""
Top-N model rankings — horizontal bar chart with tier separators.
Bars within 5% of the top score are bracketed in the same tier.
"""
import pandas as pd
import plotly.graph_objects as go

from data.workload_mix import resolve_mix, fill_note, fill_hover, mark_price, filled_flags

from components.charts.constants import (
    plot_text,
    PROVIDER_COLORS, DEFAULT_COLOR, clean_model_name,
    BG as _BG, GRID as _GRID, TICK as _TICK, AXIS as _AXIS, FONT as _FONT,
    empty_figure, unique_labels, bar_weights_style, row_is_open,
    dedupe_to_best_variant, text_on, OPEN_BAR_FILL_ALPHA, empty_state_figure,
)
from data.open_weights import weights_labels


def _assign_tiers(values: pd.Series, gap_pct: float = 0.05) -> list[int]:
    """
    Assign tier numbers (1 = best) based on relative gaps.
    A new tier starts when the drop from the previous model exceeds gap_pct
    of the overall range.
    """
    vals = values.tolist()
    top  = vals[-1]   # series is bottom-to-top (reversed)
    rng  = top - vals[0] if top != vals[0] else 1
    tiers, current = [], 1
    prev = top
    for v in reversed(vals):
        if prev > 0 and (prev - v) / rng > gap_pct:
            current += 1
        tiers.append(current)
        prev = v
    return list(reversed(tiers))


def build_rankings(df: pd.DataFrame, top_n: int = 25, metric: str = "intelligence",
                   basis=None) -> go.Figure:
    """Horizontal bar chart of top-N models by the chosen metric.

    ``basis`` is the workload MIX the prices are at. Value divides by that
    price, so its axis and title name the mix; every price label does too."""
    basis = resolve_mix(basis)
    # One bar per model family, its best-scoring tier. AA publishes up to five
    # effort tiers per model, so under "All variants" Claude Opus 5.5 held
    # three of the top 25 slots and Claude Fable five — a leaderboard of
    # configurations, not models. With an EFFORT set the frame already holds
    # one row per family and this is a no-op.
    valid = dedupe_to_best_variant(df[df["quality"] > 0])

    if metric == "value":
        valid = valid[valid["price"] > 0].copy()
        valid["_metric"] = valid["quality"] / valid["price"]
        x_col, x_label, title_metric = ("_metric", f"AA Score per $ / 1M tokens · {basis.short}",
                                        f"Value (score/$ · {basis.short})")
    elif metric == "speed":
        valid = valid[valid["speed"] > 0].copy()
        valid["_metric"] = valid["speed"]
        x_col, x_label, title_metric = "_metric", "Speed (tokens / second)", "Speed"
    else:
        valid["_metric"] = valid["quality"]
        x_col, x_label, title_metric = "_metric", "AA Intelligence Index", "Intelligence"

    if valid.empty:
        # Reachable from the UI: any filter combination matching nothing used to
        # raise IndexError out of _assign_tiers rather than render.
        return empty_state_figure(f"Top Models by {title_metric}", "No models match these filters",
                                  "Clear the search, widen PROVIDER, or lower MIN SCORE")

    ranked = valid.sort_values("_metric", ascending=False).head(top_n).copy()
    # The title counts what is drawn: callers pass min(25, rows) on the frame
    # BEFORE the family dedupe.
    top_n = len(ranked)
    # Intelligence is a property of the model, so this view carries open-weight
    # models no API host sells. Value and Speed cannot: their `> 0` filters above
    # drop rows whose price and speed are NaN, which is exactly what those rows
    # are. Counting them in the subtitle keeps the inclusion visible rather than
    # letting an unbuyable model sit silently among buyable ones.
    _n_self_host = int(ranked.get("self_host", pd.Series(dtype=bool)).eq(True).sum())
    _self_host_note = (
        f"  ·  {_n_self_host} self-host only (no API price)" if _n_self_host else ""
    )
    # Reverse for bottom-up bar display
    ranked = ranked.iloc[::-1].reset_index(drop=True)

    colors = [PROVIDER_COLORS.get(p, DEFAULT_COLOR) for p in ranked["provider"]]
    # clean_model_name truncates at 32 chars, which collapsed distinct models
    # onto one categorical row — Plotly then stacked both bars there and the
    # shorter one could never be hovered.
    short_names = pd.Series(
        unique_labels(ranked["model"].apply(clean_model_name)), index=ranked.index
    )

    speed_str = ranked["speed"].apply(
        lambda s: f"{s:.0f} tok/s" if pd.notna(s) and s > 0 else "N/A"
    )
    _flags = filled_flags(ranked)
    price_str = pd.Series([
        f"{mark_price(p, f)}/M · {basis.short}{h}" if pd.notna(p) and p > 0 else "N/A"
        for p, f, h in zip(ranked["price"], _flags, fill_hover(ranked))
    ], index=ranked.index)
    latency_str = ranked["latency"].apply(
        lambda l: f"{l:.2f}s" if pd.notna(l) and l > 0 else "N/A"
    )

    hover = (
        "<b>%{customdata[0]}</b><br>"
        "Provider: %{customdata[1]}<br>"
        f"{title_metric}: %{{x:.1f}}<br>"
        "Price: %{customdata[2]}<br>"
        "Speed: %{customdata[3]}<br>"
        "Latency (TTFT): %{customdata[4]}<br>"
        "Weights: %{customdata[5]}<br>"
        "<extra></extra>"
    )
    # HOLLOW = open weights: an open bar is a provider-colour outline over a
    # faint fill; closed bars stay solid. Self-host rows are open by
    # construction (they come from AA's open-weights catalogue).
    is_open = row_is_open(ranked)
    weights_str = weights_labels(ranked)

    max_metric = ranked["_metric"].max() or 1
    fig = go.Figure()

    # Background track
    fig.add_trace(go.Bar(
        y=short_names,
        x=[max_metric * 1.05] * len(ranked),
        orientation="h",
        marker=dict(color="rgba(255,255,255,0.03)", line=dict(width=0)),
        hoverinfo="skip",
        showlegend=False,
    ))

    # Actual bars
    fig.add_trace(go.Bar(
        y=short_names,
        x=ranked["_metric"],
        orientation="h",
        marker=dict(opacity=0.85, **bar_weights_style(colors, is_open)),
        customdata=list(zip(ranked["model"].map(plot_text), ranked["provider"].map(plot_text),
                            price_str, speed_str, latency_str, weights_str)),
        hovertemplate=hover,
        showlegend=False,
        text=ranked["_metric"].apply(lambda q: f"{q:.0f}"),
        # Upright, at the bar's end, in a colour read off the bar actually on
        # screen: Plotly rotated inside labels 90° whenever a bar was too thin
        # for them flat, and a fixed 60%-white label was 1.6:1 on OpenAI's
        # light grey. Hollow (open-weights) bars are a faint tint, so they get
        # light text like the background.
        textposition="inside",
        textangle=0,
        insidetextanchor="end",
        constraintext="none",
        insidetextfont=dict(
            color=[text_on(c, OPEN_BAR_FILL_ALPHA * 0.85 if o else 0.85)
                   for c, o in zip(colors, is_open)],
            size=11, family=_FONT),
    ))

    # Provider label on the right (with price sub-label). Collected into a list
    # rather than added with fig.add_annotation, because update_layout(
    # annotations=tier_annotations) below REPLACES the layout's annotation
    # tuple — every one of these 25 labels was being silently discarded and the
    # chart shipped with only the two tier tags.
    annotations = []
    for i, row in ranked.iterrows():
        # An open-weight model no host sells has no price to print. Saying so
        # matters more than the blank does: without it a reader takes a row on a
        # leaderboard of purchasable models as purchasable. See
        # data.local_models.unhosted_ranking_rows.
        if row.get("self_host"):
            price_tag = "  <span style='color:#555'>self-host</span>"
        elif pd.notna(row["price"]) and row["price"] > 0:
            price_tag = (f"  <span style='color:#555'>"
                         f"{mark_price(row['price'], row.get('cache_price_filled'))}/M</span>")
        else:
            price_tag = ""
        annotations.append(dict(
            x=max_metric * 1.06,
            y=short_names[i],
            # Provider identity is the text itself; keeping it at the chart's
            # body grey rather than the provider hue puts this 10px label at
            # 9.9:1 instead of the 3:1 several palette entries sit at.
            text=f"{plot_text(row['provider'])}{price_tag}",
            showarrow=False,
            xanchor="left",
            font=dict(size=10, family=_FONT, color="#999999"),
            xref="x", yref="y",
        ))

    # ── Tier separator lines ──────────────────────────────────────────────────
    # Separate tiers: a new tier begins when the gap between adjacent models
    # exceeds 5% of the full range. Draw a subtle dashed line between tiers.
    tiers = _assign_tiers(ranked["_metric"], gap_pct=0.08)
    tier_changes = []
    for i in range(1, len(tiers)):
        if tiers[i] != tiers[i - 1]:
            # Line falls between index i-1 and i (in the reversed/bottom-up list)
            tier_changes.append(i - 0.5)

    for y_pos in tier_changes:
        fig.add_shape(
            type="line",
            x0=0, x1=max_metric * 1.25,
            y0=y_pos, y1=y_pos,
            # 10% white dots vanished over every coloured bar, so the title's
            # "dashed lines = tier boundaries" pointed at nothing visible.
            line=dict(color="rgba(255,255,255,0.32)", width=1, dash="dash"),
            xref="x", yref="y", layer="above",
        )
        # Tier label
        tier_num = tiers[int(y_pos + 0.5)]
        annotations.append(dict(
            x=max_metric * 1.27,
            y=y_pos,
            text=f"T{tier_num}",
            showarrow=False,
            xanchor="left",
            font=dict(size=9, family=_FONT, color="#777777"),
            xref="x", yref="y",
        ))

    height = max(400, top_n * 26)

    fig.update_layout(
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(family=_FONT, color="#999999", size=12),
        title=dict(
            text=(
                f"Top {top_n} Models by {title_metric}"
                f"  <span style='font-size:12px;color:#777777;font-weight:400'>"
                # Value divides by the price, so a row priced with no AA cache
                # price is ranked on that assumption; the note leads (titles
                # do not wrap). Other metrics ignore price: no note.
                + (fill_note(ranked, basis) if metric == "value" else "")
                + f"  ·  one per model family  ·  {x_label}{_self_host_note}"
                + ("  ·  hollow = open weights" if is_open.any() else "")
                + "  ·  dashed lines = tier boundaries (8% gap)</span>"
            ),
            font=dict(size=15, color="#f2f2f2", family=_FONT, weight=600),
            x=0.0, xanchor="left",
            pad=dict(l=20, t=16),
        ),
        xaxis=dict(
            title=dict(text=x_label, font=dict(color=_AXIS, size=12), standoff=12),
            gridcolor=_GRID, zerolinecolor="rgba(255,255,255,0.06)", zerolinewidth=1,
            tickfont=dict(color=_TICK, size=11, family=_FONT),
            showgrid=True, showline=False, ticks="",
            range=[0, max_metric * 1.3],
        ),
        yaxis=dict(
            tickfont=dict(color="#999999", size=11, family=_FONT),
            showgrid=False, showline=False, ticks="",
            automargin=True,
        ),
        barmode="overlay",
        margin=dict(l=20, r=120, t=52, b=36),
        height=height,
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#161616", bordercolor="rgba(255,255,255,0.1)",
            font=dict(color="#f2f2f2", size=12, family=_FONT), namelength=-1,
        ),
        annotations=annotations,
    )

    return fig
