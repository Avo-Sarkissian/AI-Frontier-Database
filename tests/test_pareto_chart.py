# tests/test_pareto_chart.py
"""Invariants for the Overview tab's Cost vs. Intelligence scatter.

These pin the defects found in the 2026-08-09 audit: unreadable log-axis
ticks, a legend taller than the plot area, bubbles that rescale when filters
change, marker occlusion, and a literal "r = nan" annotation.
"""
import math

import pandas as pd
import pytest

from components.charts.constants import (
    PROVIDER_COLORS, PROVIDER_SHAPES, DEFAULT_SHAPE, MAX_LEGEND_PROVIDERS, UNTIMED_RIM,
    SPOTLIGHT_PROVIDERS, canonical_provider,
)


# --- OKLab ΔE, mirroring the data-viz palette validator ----------------------

def _srgb_to_oklab(hex_color):
    h = hex_color.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def _delta_e(a, b):
    pa, pb = _srgb_to_oklab(a), _srgb_to_oklab(b)
    return 100 * math.dist(pa, pb)


NORMAL_VISION_FLOOR = 15.0   # OKLab ΔE×100, the validator's hard gate
from components.charts.pareto import build_pareto_scatter
from data.ingest import get_models


@pytest.fixture(scope="module")
def real_df():
    return get_models()


@pytest.fixture(scope="module")
def fig(real_df):
    return build_pareto_scatter(real_df)


def _marker_traces(figure):
    return [t for t in figure.data if getattr(t, "mode", "") == "markers"]


def _legend_traces(figure):
    return [t for t in figure.data if getattr(t, "showlegend", None) is not False]


def _series(figure):
    """One entry per legend series, in legend order: (name, points, colour, symbol).

    A provider can span two traces — its filled bubbles and a hollow layer for
    models with no measured speed — joined by legendgroup. The legend, the
    colour and the shape belong to the series, so that is what these count.
    """
    out = {}
    for t in _marker_traces(figure):
        key = t.legendgroup or t.name
        if key not in out:
            out[key] = [t.name, 0, t.marker.color, str(t.marker.symbol)]
        assert t.marker.color == out[key][2], f"{key} drawn in two colours"
        out[key][1] += len(t.x)
    return [tuple(v) for v in out.values()]


# --- x axis ------------------------------------------------------------------

def test_log_xaxis_declares_explicit_ticks(fig):
    """Without tickvals Plotly falls back to D2 minor ticks and renders the
    nonsense sequence '2 5 0.1 2 5 1 2 5 10 2 5 100'."""
    xa = fig.layout.xaxis
    assert xa.type == "log"
    assert xa.tickvals, "log x axis must declare explicit tickvals"
    assert xa.ticktext, "log x axis must declare explicit ticktext"
    assert len(xa.tickvals) == len(xa.ticktext)


def test_xaxis_tick_labels_are_prices_not_bare_mantissas(fig):
    """The leftmost label used to read '2' for a $0.02 model."""
    assert all(t.startswith("$") for t in fig.layout.xaxis.ticktext)


def test_xaxis_ticks_span_the_data(fig, real_df):
    priced = real_df[(real_df["price"] > 0) & (real_df["quality"] > 0)]
    lo, hi = priced["price"].min(), priced["price"].max()
    vals = list(fig.layout.xaxis.tickvals)
    assert min(vals) <= lo * 1.5 and max(vals) >= hi / 1.5


# --- legend ------------------------------------------------------------------

def test_legend_is_horizontal_so_every_lab_fits(fig):
    """A 25-entry VERTICAL legend is ~487px tall against a ~300px plot area,
    so Plotly clipped it behind a scrollbar. Overview names every lab now
    (2026-12-01), so the legend must be the horizontal one that wraps."""
    assert fig.layout.legend.orientation == "h"


def test_major_providers_appear_in_legend(fig, real_df):
    """Alphabetical ordering used to push OpenAI/Meta/Mistral below the fold."""
    top2 = list(real_df["provider"].value_counts().head(2).index)
    names = {t.name for t in _legend_traces(fig)}
    for provider in top2:
        assert provider in names, f"{provider} missing from legend"


def test_legend_is_ordered_by_model_count_not_alphabetically(fig):
    """Alphabetical order buried the majors; densest provider must lead."""
    named = [s for s in _series(fig) if s[0] != "Other"]
    sizes = [s[1] for s in named]
    # The fixture draws the whole catalogue, every tier, so drawn = reference.
    assert sizes == sorted(sizes, reverse=True), (
        f"legend not count-ordered: {[(s[0], s[1]) for s in named]}"
    )


def test_other_bucket_sorts_last(fig):
    names = [s[0] for s in _series(fig)]
    if "Other" in names:
        assert names[-1] == "Other"


# --- encoding integrity ------------------------------------------------------

def test_legend_providers_have_unique_colors(fig):
    """OpenAI and AI21 Labs both shipped #34d399."""
    colors = [s[2] for s in _series(fig)]
    assert len(colors) == len(set(colors)), f"duplicate provider colors: {colors}"


def test_legend_providers_have_unique_shapes(fig):
    """The subtitle claims 'shape = provider'; it must be true for
    every provider the legend actually names."""
    shapes = [s[3].removesuffix("-open") for s in _series(fig) if s[0] != "Other"]
    assert len(shapes) == len(set(shapes)), f"duplicate provider shapes: {shapes}"


def test_no_duplicate_colors_in_the_palette():
    dupes = {}
    for name, hexv in PROVIDER_COLORS.items():
        dupes.setdefault(hexv, []).append(name)
    collisions = {k: v for k, v in dupes.items() if len(v) > 1}
    assert not collisions, f"palette color collisions: {collisions}"


def test_every_colored_provider_also_has_a_shape():
    missing = sorted(set(PROVIDER_COLORS) - set(PROVIDER_SHAPES))
    assert not missing, f"providers with a color but no shape: {missing}"


def test_spotlight_shapes_are_distinct_and_not_all_one_family():
    """Shape is the secondary encoding that makes the 6-8 CVD floor legal, so
    it has to actually separate marks. star-triangle-up read as identical to
    triangle-up at bubble sizes, which is why NVIDIA moved to hourglass."""
    shapes = [PROVIDER_SHAPES[p] for p in SPOTLIGHT_PROVIDERS]
    assert len(shapes) == len(set(shapes)), f"duplicate spotlight shapes: {shapes}"
    families = {}
    for s in shapes:
        families.setdefault(s.split("-")[0], []).append(s)
    crowded = {k: v for k, v in families.items() if len(v) > 2}
    assert not crowded, f"too many look-alike marks in one family: {crowded}"


def test_spotlight_providers_are_fully_specified():
    for p in SPOTLIGHT_PROVIDERS:
        assert p in PROVIDER_COLORS, f"spotlight provider {p} has no color"
        assert p in PROVIDER_SHAPES, f"spotlight provider {p} has no shape"
    assert MAX_LEGEND_PROVIDERS == len(SPOTLIGHT_PROVIDERS)


def test_spotlight_palette_clears_the_normal_vision_floor():
    """The ten spotlight colors can all share the Overview scatter, so every
    pair must be separable — the data-viz validator's hard gate is ΔE >= 15
    (OKLab x100) with all pairs in play. Re-run the validator before editing
    any of these hexes:
      node scripts/validate_palette.js "<hexes>" --mode dark \
           --surface "#111111" --pairs all
    """
    hexes = [PROVIDER_COLORS[p] for p in SPOTLIGHT_PROVIDERS]
    worst, pair = math.inf, None
    for i in range(len(hexes)):
        for j in range(i + 1, len(hexes)):
            d = _delta_e(hexes[i], hexes[j])
            if d < worst:
                worst, pair = d, (SPOTLIGHT_PROVIDERS[i], SPOTLIGHT_PROVIDERS[j])
    assert worst >= NORMAL_VISION_FLOOR, (
        f"{pair} only ΔE {worst:.1f} apart (floor {NORMAL_VISION_FLOOR})"
    )


def test_every_lab_gets_its_own_series_and_every_tier_is_drawn(fig, real_df):
    """Overview showed 12 labs and folded the rest into grey "Other", and drew
    one variant per family even with EFFORT on "All variants": 52 of 109 rows.
    The owner asked for the whole market (2026-12-01)."""
    names = {t.name for t in _marker_traces(fig)}
    assert "Other" not in names
    plotted = real_df[(real_df["price"] > 0) & (real_df["quality"] > 0)]
    assert names == set(plotted["provider"].map(canonical_provider))
    assert sum(len(t.x) for t in _marker_traces(fig)) == len(plotted)


def test_shapes_are_stable_under_a_provider_filter(real_df):
    full = build_pareto_scatter(real_df, full_df=real_df)
    want = {t.name: str(t.marker.symbol).split("-open")[0] for t in _marker_traces(full)}
    top = real_df["provider"].value_counts().index[-1]
    sub = build_pareto_scatter(real_df[real_df["provider"] == top], full_df=real_df)
    for t in _marker_traces(sub):
        assert str(t.marker.symbol).split("-open")[0] == want[t.name]


# --- bubble sizing -----------------------------------------------------------

def _sizes_by_model(figure):
    out = {}
    for t in _marker_traces(figure):
        for cd, size in zip(t.customdata, t.marker.size):
            out[cd[0]] = size
    return out


def test_bubble_size_is_invariant_under_filtering(real_df):
    """Sizes were normalized against the filtered subset's max speed, so a
    model appeared to get faster when the user narrowed the provider filter."""
    full = _sizes_by_model(build_pareto_scatter(real_df))
    top_provider = real_df["provider"].value_counts().index[0]
    subset = real_df[real_df["provider"] == top_provider]
    filtered = _sizes_by_model(build_pareto_scatter(subset))
    shared = set(full) & set(filtered)
    assert shared, "no overlapping models to compare"
    for model in shared:
        assert full[model] == pytest.approx(filtered[model]), (
            f"{model} resized {full[model]} -> {filtered[model]} under filtering"
        )


def test_bubbles_are_bounded_to_limit_occlusion(fig):
    """36px bubbles buried 19 models entirely, making them unhoverable."""
    for t in _marker_traces(fig):
        for s in t.marker.size:
            assert 0 < s <= 26, f"bubble diameter {s}px exceeds occlusion budget"


def test_markers_have_a_visible_separating_outline(fig):
    """line.color was rgba(0,0,0,0) — dead config that let the dense sub-$1
    cluster merge into an undifferentiated blob."""
    for t in _marker_traces(fig):
        line = t.marker.line
        assert line.width and line.width > 0
        assert "rgba(0,0,0,0)" not in str(line.color)


# --- correlation annotation --------------------------------------------------

def test_no_nan_correlation_annotation_for_single_model(real_df):
    """Searching one model left 'r = nan  (log price vs quality)' on screen."""
    one = real_df[real_df["price"] > 0].head(1)
    out = build_pareto_scatter(one)
    for ann in (out.layout.annotations or []):
        assert "nan" not in str(ann.text).lower()


def test_correlation_annotation_present_for_full_data(fig):
    texts = " ".join(str(a.text) for a in (fig.layout.annotations or []))
    assert "r = " in texts and "nan" not in texts.lower()


def test_empty_frame_does_not_raise(real_df):
    empty = real_df.iloc[0:0]
    out = build_pareto_scatter(empty)
    assert out is not None


def test_spotlight_separates_from_the_grey_other_bucket():
    """Spotlight bubbles sit beside the grey "Other" series constantly, so it is
    a mark to be told apart from, not background.

    The palette this replaced never checked it and violated it twice: NVIDIA
    #777221 at ΔE 12.3 and Alibaba #b46eb6 at 15.0 against #6b7280.
    """
    from components.charts.constants import DEFAULT_COLOR

    for provider in SPOTLIGHT_PROVIDERS:
        d = _delta_e(PROVIDER_COLORS[provider], DEFAULT_COLOR)
        assert d >= NORMAL_VISION_FLOOR, (
            f"{provider} ({PROVIDER_COLORS[provider]}) is only ΔE {d:.1f} from "
            f'the "Other" bucket {DEFAULT_COLOR} (floor {NORMAL_VISION_FLOOR})'
        )


# --- unmeasured speed --------------------------------------------------------

def _two_models_at_one_point():
    """A fast model and one AA has not timed yet, at the same price and score.

    The live case: Gemini 4 Argon (High) shipped with speed 0 at $8.00 / 52.6,
    so it drew at the 7px floor directly beneath GPT-6.1 Sol's 16px diamond at
    $8.00 / 51.8 — the #2 model in the catalogue, invisible on the Overview.
    """
    return pd.DataFrame([
        dict(model="Timed", provider="OpenAI", price=8.0, quality=52.0,
             speed=300.0, latency=1.0, context="1m"),
        dict(model="Untimed", provider="Google", price=8.0, quality=52.5,
             speed=0.0, latency=0.0, context="1m"),
    ])


def _trace_of(figure, model):
    for t in _marker_traces(figure):
        if any(cd[5] == model for cd in t.customdata):
            return t
    raise AssertionError(f"{model} is not drawn")


def test_unmeasured_speed_is_drawn_above_every_filled_bubble():
    out = build_pareto_scatter(_two_models_at_one_point())
    timed, untimed = _trace_of(out, "Timed"), _trace_of(out, "Untimed")
    assert (untimed.zorder or 0) > (timed.zorder or 0), (
        "a model with no measured speed sits at the size floor and is buried "
        "under any bubble at the same point unless it is layered above them"
    )
    # Hollow now means OPEN WEIGHTS (data/open_weights), so an untimed closed
    # model is filled with a centre dot, drawn in a light rim colour (Plotly
    # draws the dot with the marker line colour).
    assert str(untimed.marker.symbol).endswith("-dot")
    assert "-open" not in str(untimed.marker.symbol)
    assert untimed.marker.line.color == UNTIMED_RIM


def test_unmeasured_speed_is_not_encoded_as_slowest():
    """Size encodes speed, so the 7px floor claims 'slowest in the catalogue'."""
    out = build_pareto_scatter(_two_models_at_one_point())
    untimed = _trace_of(out, "Untimed")
    hover = " ".join(str(cd[2]) for cd in untimed.customdata)
    assert "not yet measured" in hover
    title = str(out.layout.title.text)
    assert "centre dot = no speed yet" in title
    assert "hollow" not in title, "no open-weights model is drawn, so no hollow key"


def test_unmeasured_overlay_toggles_with_its_provider(fig):
    """The overlay is a second trace; the legend entry must hide both."""
    for t in _marker_traces(fig):
        assert t.legendgroup == t.name


def test_title_does_not_mention_hollow_markers_when_every_speed_is_measured():
    df = _two_models_at_one_point().iloc[:1]
    assert "hollow" not in str(build_pareto_scatter(df).layout.title.text)


def test_speed_quadrant_says_how_many_untimed_families_it_omits():
    """The Speed view cannot place an untimed model; it must not drop it silently."""
    from components.charts.quadrant import build_quadrant

    df = _two_models_at_one_point()
    assert "1 without a measured speed not shown" in str(build_quadrant(df).layout.title.text)
    assert "without a measured speed" not in str(build_quadrant(df.iloc[:1]).layout.title.text)


def _speed_market():
    rows = [("Smart", 60.0, 50.0), ("Middle", 45.0, 150.0), ("Fast", 20.0, 400.0),
            ("Dominated", 40.0, 120.0), ("Slow twin", 59.0, 50.0)]
    return pd.DataFrame([dict(model=m, provider="OpenAI", price=2.0, quality=q, speed=s,
                              latency=1.0, context="1m") for m, q, s in rows])


def test_speed_view_draws_the_speed_quality_frontier():
    """All three X AXIS views carry the page's headline line. On Speed it joins
    the models nothing beats on both speed and score; a dominated model or a
    slower twin with a lower score never sits on it."""
    from components.charts.quadrant import build_quadrant
    fig = build_quadrant(_speed_market())
    line = next(t for t in fig.data if t.name == "Pareto Frontier")
    assert list(line.x) == [50.0, 150.0, 400.0]
    assert list(line.y) == [60.0, 45.0, 20.0]
    labels = {a.text for a in fig.layout.annotations}
    assert {"Smart", "Middle", "Fast"} <= labels and "Dominated" not in labels


def test_speed_frontier_is_market_wide_and_a_filter_only_hides_points():
    from components.charts.quadrant import build_quadrant
    full = _speed_market()
    fig = build_quadrant(full[full["model"] != "Fast"], full_df=full)
    line = next(t for t in fig.data if t.name == "Pareto Frontier")
    # "Dominated" is beaten by Middle in the market, so hiding Fast never
    # promotes it onto the line.
    assert list(line.y) == [60.0, 45.0]
