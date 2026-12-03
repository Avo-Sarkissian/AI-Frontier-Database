"""
Shared chart constants — imported by all chart modules.
Single source of truth for colors and styling.
"""
import math as _math
import re as _re
import pandas as _pd

from components.charts import auto_palette as _auto_palette

# Ordered from most-specific to least-specific so longer matches win
_NAME_SUBS = [
    # AA's Claude 5.5 / Fable 5.1 tiers all read "(Max, Default Fallback)":
    # the qualifier is identical on every tier, so it carries no information
    # and cost 18 characters of every label (truncating the effort itself).
    (_re.compile(r',\s*Default\s+Fallback\s*\)',   _re.I), ')'),
    (_re.compile(r'\(\s*Adaptive\s+Reasoning\s*\)', _re.I), '(AR)'),
    (_re.compile(r'\(\s*Non-reasoning\s*\)',          _re.I), '(NR)'),
    (_re.compile(r'\(\s*Reasoning\s*\)',              _re.I), '(R)'),
    (_re.compile(r'\(\s*xhigh\s*\)',                 _re.I), '(XH)'),
    (_re.compile(r'\(\s*minimal\s*\)',               _re.I), '(min)'),
    (_re.compile(r'\(\s*high\s*\)',                  _re.I), '(H)'),
    (_re.compile(r'\(\s*medium\s*\)',                _re.I), '(M)'),
    (_re.compile(r'\(\s*low\s*\)',                   _re.I), '(L)'),
]


_FALLBACK_RE = _NAME_SUBS[0][0]


def drop_fallback(name) -> str:
    """The model name without AA's ", Default Fallback" qualifier, which every
    Claude tier carries identically. For lists and tables that otherwise show
    the full name."""
    return _FALLBACK_RE.sub(")", str(name))


def context_k(value) -> float:
    """Parse a context string to thousands of tokens: '128k' -> 128.0, '1m' -> 1000.0.

    ONE parser, because there were two and they disagreed.
    components/charts/context_chart.py had no 'M' case at all, so '1m' and '2m'
    both became NaN — silently dropping 52 of 148 models, every one of them a
    long-context model, from a chart whose entire subject is context length. Its
    1M reference line could therefore never draw while its 1M tick was always
    present. The radar's copy parsed 'm' correctly. A module that looks finished
    and is wrong in exactly its own subject matter is a loaded gun.
    """
    if value is None:
        return float("nan")
    s = str(value).strip().lower().replace(",", "")
    if not s or s in ("nan", "none", "--"):
        return float("nan")
    try:
        if s.endswith("m"):
            return float(s[:-1]) * 1000
        if s.endswith("k"):
            return float(s[:-1])
        raw = float(s)
    except ValueError:
        return float("nan")
    # A bare number is raw tokens unless it is already small enough to be K.
    return round(raw / 1000, 1) if raw > 10000 else raw


def plot_text(value) -> str:
    """Escape a scraped string for Plotly's rendered-text sinks.

    Every HTML sink in this app is escaped. The Plotly text path was escaped
    nowhere — and Plotly's own renderer treats those strings as a small markup
    dialect: its allowed-tag table includes `a` and `span`, and convertToTspans
    builds a real SVG anchor. Rendered against the pinned bundle, a poisoned
    model name produced four live links styled as first-party chart labels, in
    the tick labels, the legend, an annotation and a treemap slice.

    Not XSS — the href allowlist has no `javascript:` and the CSP forbids inline
    script — but a clickable link inside a pricing chart is a phishing surface,
    and `<span style=…>` lets scraped text restyle the chart. `%` is escaped too
    so a name can never smuggle a `%{…}` hovertemplate directive.

    The committed feed is clean today (0 cells with `<>&"'` across all three
    CSVs). This is a choke point, not a reaction.
    """
    text = "" if value is None else str(value)
    return (text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("%", "&#37;"))


def clean_model_name(name: str, max_len: int = 32) -> str:
    """Abbreviate verbose model name suffixes for display, escaped for Plotly."""
    for pattern, repl in _NAME_SUBS:
        name = pattern.sub(repl, name)
    if len(name) > max_len:
        name = name[:max_len - 1] + '…'
    return plot_text(name)


_BASE_MODEL_RE = _re.compile(r'\s*\([^)]*\)\s*$')


def family_label(name: str, max_len: int = 26) -> str:
    """A point label for a chart that shows ONE row per model family: the
    family name with the effort / snapshot parenthetical dropped, escaped and
    truncated. The hover still names the exact variant."""
    return clean_model_name(base_model_name(str(name)), max_len=max_len)


def base_model_name(name: str) -> str:
    """Strip a trailing parenthetical (reasoning effort, snapshot date, …) to
    get the underlying model family name, e.g. 'GPT-5.5 (xhigh)' -> 'GPT-5.5'."""
    stripped = _BASE_MODEL_RE.sub('', name).strip()
    return stripped or name


# ── Reasoning effort ──────────────────────────────────────────────────────────
# Artificial Analysis benchmarks the same model at several reasoning efforts and
# publishes each as its own row, so "how smart is this model" has no single
# answer. The spread is not a rounding detail: GPT-5.6 Luna runs 33.9 to 52.3
# across its five tiers — 18.5 points, wider than the gap between the best model
# in the catalogue and the 40th — and Claude Opus 5 runs 52.5 to 63.0. Price per
# token is IDENTICAL across a model's tiers (measured: 0 of 24 base models vary),
# so effort changes what you get rather than the rate you pay.
#
# Untreated, that let one family occupy five of the top 25 leaderboard slots and
# made any cross-provider comparison a question of which tier each lab happened
# to publish.
#
# Ordered strongest to weakest. The label is what the control shows.
EFFORT_LEVELS: tuple[tuple[str, str], ...] = (
    ("max",     "Max"),
    ("xhigh",   "Extra high"),
    ("high",    "High"),
    ("medium",  "Medium"),
    ("low",     "Low"),
    ("minimal", "Minimal"),
)

_EFFORT_RANK = {slug: i for i, (slug, _) in enumerate(EFFORT_LEVELS)}

# Matches a trailing effort clause in every shape AA uses: a bare "(high)", a
# qualified "(Adaptive Reasoning, Max Effort)", and the effort FOLLOWED by a
# qualifier — "(Max, Default Fallback)", the shape of every Claude 5.5 / Fable
# 5.1 tier. The effort must be a whole comma-separated item of the trailing
# parenthetical, so a parenthetical that is not an effort — "(Reasoning)",
# "(Non-reasoning)", "(Vision)", "(High-res)", a snapshot date — does not match
# and the row keeps its single variant. Missing the qualified-after shape left
# every tier of those models unlabelled, so EFFORT=Low still showed their Max row.
_EFFORT_RE = _re.compile(
    r"\((?:[^()]*?,\s*)?(max|xhigh|high|medium|low|minimal)(?:\s+effort)?"
    r"(?:\s*,[^()]*)?\)\s*$",
    _re.I,
)


def effort_of(name: str) -> str | None:
    """The reasoning effort a model name declares, or None if it declares one
    configuration only."""
    m = _EFFORT_RE.search(str(name))
    return m.group(1).lower() if m else None


def select_effort(df: _pd.DataFrame, effort: str | None = None) -> _pd.DataFrame:
    """One row per model, choosing WHICH variant represents it.

    This SELECTS, it does not filter. Two thirds of the catalogue publishes a
    single configuration, so filtering to rows literally labelled "medium" would
    drop 155 models to 9 and empty most of the dashboard. Instead every model is
    always represented; ``effort`` only decides which of its tiers speaks for it.

    ``effort=None`` (or an unknown value) keeps the previous behaviour exactly —
    the highest-quality variant — which is what dedupe_to_best_variant did and
    what Overview has always shown.

    A model that does not publish the requested tier falls back to its nearest
    published one, preferring the stronger side of the gap, because a model
    absent from a comparison reads as "cannot do this" rather than "was not
    benchmarked at this setting".
    """
    if df.empty or "model" not in df.columns:
        return df
    working = df.copy()
    working["_base_model"] = working["model"].apply(base_model_name)

    want = _EFFORT_RANK.get(str(effort).lower()) if effort else None
    if want is None:
        # Stable, so two variants tied on quality resolve by catalogue order
        # the same way in every pandas build rather than by quicksort's whim.
        return (
            working.sort_values("quality", ascending=False, kind="mergesort")
            .drop_duplicates("_base_model", keep="first")
            .drop(columns="_base_model")
        )

    # Distance from the requested tier. An unlabelled row is ranked LAST rather
    # than treated as a match: within a model that also publishes labelled
    # tiers, "(Non-reasoning)" is a different configuration, not an answer to
    # "max effort". Scoring it 0 made it win every request — Grok 4.3 answered
    # "max" with its 25.0 non-reasoning row while a 36.9 medium row sat beside
    # it, so raising the effort setting LOWERED the score.
    #
    # The sentinel still leaves the common case right: when a model publishes
    # nothing but an unlabelled row, every candidate ties at _UNLABELLED and
    # quality decides, which is the previous behaviour exactly.
    #
    # Ties break toward the stronger tier, then toward quality, so the choice is
    # deterministic across pandas versions — see spotlight_split for what a
    # non-total order costs here.
    _UNLABELLED = len(EFFORT_LEVELS) + 1

    def _distance(name: str) -> tuple[int, int]:
        rank = _EFFORT_RANK.get(effort_of(name) or "", None)
        if rank is None:
            return (_UNLABELLED, 0)
        return (abs(rank - want), 0 if rank <= want else 1)

    dist = working["model"].apply(_distance)
    working["_eff_gap"] = [d[0] for d in dist]
    working["_eff_side"] = [d[1] for d in dist]
    return (
        working.sort_values(
            ["_eff_gap", "_eff_side", "quality"], ascending=[True, True, False],
            kind="mergesort",
        )
        .drop_duplicates("_base_model", keep="first")
        .drop(columns=["_base_model", "_eff_gap", "_eff_side"])
    )


def dedupe_to_best_variant(df: _pd.DataFrame) -> _pd.DataFrame:
    """Collapse same-family variants (reasoning-effort tiers, dated snapshots,
    …) to a single row — the highest-quality variant per family.

    Providers publish wildly different numbers of variants per model (OpenAI
    benchmarks five reasoning-effort tiers per GPT-5 model, Anthropic
    benchmarks one or two, some models only have one row at all), so plotting
    every row lets a single family dominate a landscape chart with near-
    duplicate points at the same price. Keeping only the peak variant makes
    the "best this model can do" comparison fair across providers.

    Kept as a named function because pareto and quadrant both call it and it
    names the intent at those call sites; the behaviour is select_effort's
    default, so there is only one implementation to keep correct.
    """
    return select_effort(df, None)


# Providers occasionally get renamed upstream by Artificial Analysis. Map the
# retired spelling onto the current one so a rename never silently drops a
# provider into the grey "Other" bucket (which is what happened to Microsoft,
# whose models rendered grey while a colour sat unused under "Microsoft Azure").
PROVIDER_ALIASES: dict[str, str] = {
    "Microsoft Azure": "Microsoft",
    "xAI":             "SpaceXAI",
}


def canonical_provider(name: str) -> str:
    """Resolve a provider name to the spelling the palette is keyed by."""
    return PROVIDER_ALIASES.get(name, name)


# --- Artificial Analysis is the palette's source of truth ---------------------
# AA publishes a `modelCreatorColor` per company and paints it on their own
# charts. Ours mirror it, so a reader who knows a lab's colour from AA finds the
# same lab here. Read 2026-09-01 off the leaderboard, text-to-image, video and
# text-to-speech payloads and checked against the rendered SVG fills, not just
# the JSON: `AA_CREATOR_COLORS` below is that map, verbatim.
#
# WHERE THE MIRROR CANNOT BE EXACT, AND WHY.
# AA's charts label every bar with a logo and a model name, so colour there is
# decoration on a row that is already identified. Two labs may share a hue at no
# cost. The Overview scatter has ~150 unlabelled bubbles, where colour IS the
# identity, so the same set has to clear the all-pairs floors. Run through the
# data-viz validator, AA's palette fails on any surface:
#
#   Alibaba #ff7018 / Mistral #fd6f00   ΔE  0.7 normal vision (floor 15)
#   Google  #34A853 / NVIDIA  #76b900   ΔE  9.2
#   Anthropic       / Alibaba           ΔE  9.7
#   OpenAI  #1f1f1f on #111111          1.15:1 contrast — invisible
#
# Three rules resolve it, applied in this order:
#
#   1. AA's hex verbatim wherever it clears 3:1 on #111111 and separates.
#      60 of the 103 names across all four catalogues take this path.
#   2. AA's HUE, with lightness and chroma moved as little as the floors allow.
#      OpenAI is the extreme case: AA paints it the maximum-contrast neutral
#      against their white page, so on #111111 it becomes the maximum-contrast
#      neutral the other way up — near-white, still achromatic, still the tenth
#      slot that costs the set no hue.
#   3. Labs AA paints black (#000000 and friends) keep the hue this repo
#      assigned by farthest-point search. Black has no hue to mirror.
#
# THE ORANGE QUARTET IS PROVABLY INFEASIBLE, NOT MERELY HARD.
# Anthropic 39.1°, Alibaba 45.3°, Mistral 46.8°, Amazon 64.6° — four labs inside
# a 26° band. With Anthropic pinned to AA's own #cc785c and every hue locked,
# an exhaustive sweep of 726 x 714 x 632 = 327M combinations returns ZERO legal
# assignments. Drop any one of the three and it is feasible at once (2,495 to
# 3,854 solutions). So exactly one orange must yield, and the user's standing
# collision rule decides which: the primary company keeps the colour, the others
# take something that stands out. By catalogue size that is Mistral — 8 models
# against Alibaba's 28 and Amazon's 12 — placed at the hue furthest from
# everything already on screen.
#
# Anthropic is pinned and both instructions agree on the value: AA's #cc785c and
# the #d97757 clay read off anthropic.com are ΔE 2.3 apart (hue 39.1° vs 38.8°).
# Do not "restore" either one over the other; they are the same colour.
#
# KNOWN, ACCEPTED VALIDATOR FAILURE: the dark lightness band (OKLCH L 0.48-0.67).
# The palette this replaced passed it; this one does not, and the trade is
# deliberate. A free-hue palette separates using HUE, so every slot can sit
# mid-lightness. Mirroring AA locks the hues — four of them inside 26 degrees --
# so separation has to come from LIGHTNESS, which pushes slots out of a band
# only 0.19 wide.
#
# Measured, not assumed: with Anthropic pinned to AA's #cc785c (L 0.658) there
# is NO assignment of the other six mirrored labs inside the band, exhaustively
# and with no node budget, even with the chroma floor dropped to 10% of AA's and
# the drift cap opened to dE 40. The search terminates in 59 nodes: pinning clay
# mid-band leaves nothing that both fits the band and clears dE 15 from it.
#
# Unpinning Anthropic DOES make the band satisfiable, but only by abandoning the
# mirror it exists to serve: the one solution found needs the chroma floor at
# 10% and the cap at dE 40, and it pays for the band with Amazon at #8d5407
# (dE 27.9, a dark brown, not AWS amber), NVIDIA at #91988b (dE 17.9, a grey
# green) and Anthropic itself off clay at #e7571e. A palette that satisfies the
# band by not looking like the brands is not the trade this file wants.
#
# The checks that govern legibility all pass: normal-vision floor 15.0, CVD 8.3
# protan / 8.2 tritan, contrast all >= 3:1 on #111111.
#
# Re-validate any change, and re-read AA rather than editing a hex by hand:
#   node scripts/validate_palette.js "<hexes>" --mode dark \
#        --surface "#111111" --pairs all

AA_CREATOR_COLORS: dict[str, str] = {
    "AI21 Labs":                             "#d63864",
    "AI9Stars":                              "#795bcf",
    "Alibaba":                               "#ff7018",
    "Alibaba-ATH":                           "#ff7018",
    "Allen Institute for AI":                "#f0529c",
    "Amazon":                                "#ff9900",
    "Anthropic":                             "#cc785c",
    "Apodex":                                "#0fd9d2",
    "Api Airforce":                          "#4c7fa6",
    "Arcee AI":                              "#008c8d",
    "Baidu":                                 "#2436d8",
    "Black Forest Labs":                     "#272727",
    "Bria":                                  "#5200c8",
    "ByteDance Seed":                        "#3c8bff",
    "Cohere":                                "#d18ee2",
    "Deep Cogito":                           "#5080ec",
    "DeepSeek":                              "#2243e6",
    "Eigen AI":                              "#115792",
    "Fal":                                   "#ff6b35",
    "Genmo":                                 "#8bbbe1",
    "Google":                                "#34a853",
    "Haiper":                                "#7b61ff00",
    "HiDream":                               "#1d8eff",
    "IBM":                                   "#0f62fe",
    "Ideogram":                              "#18181b",
    "ImagineArt":                            "#000000",
    "Inception":                             "#021b30",
    "InclusionAI":                           "#4fb5ff",
    "Kimi":                                  "#047afe",
    "KlingAI":                               "#ff3417",
    "Krea":                                  "#000000",
    "KwaiKAT":                               "#489034",
    "LG AI Research":                        "#df3b8a",
    "Leonardo.Ai":                           "#016db6",
    "Lightricks":                            "#000000",
    "Liquid AI":                             "#000000",
    "LongCat":                               "#2adb65",
    "Luma Labs":                             "#3face6",
    # AA dropped the "MBZUAI " prefix from this creator on 2026-09-17 (the
    # hourly refresh 8d693e4). Keyed by the name AA publishes today, because a
    # palette keyed by the retired spelling matches no row.
    "Institute of Foundation Models":        "#1521a9",
    "Meituan":                               "#f8d103",
    "Meta":                                  "#0089f4",
    "Microsoft":                             "#0078d5",
    "Microsoft AI":                          "#5f4e41",
    "Midjourney":                            "#45578c",
    "MiniMax":                               "#eb3568",
    "Mistral":                               "#fd6f00",
    "Moonvalley":                            "#030303",
    "Motif Technologies":                    "#6a93eb",
    "Multiverse Computing":                  "#f11338",
    "NVIDIA":                                "#76b900",
    "Nanbeige":                              "#023c3e",
    "Naver":                                 "#03c75b",
    "Nex AGI":                               "#0351bc",
    "Nous Research":                         "#006fa8",
    "Open Source":                           "#ffce19",
    "OpenAI":                                "#1f1f1f",
    "OpenBMB":                               "#3b62ec",
    "OpenGVLab":                             "#396099",
    "Perplexity":                            "#1b818e",
    "Pika Art":                              "#feedd1",
    "PixVerse":                              "#000000",
    "Playground AI":                         "#6858f5",
    "Prime Intellect":                       "#000000",
    "Pruna AI":                              "#9334e9",
    "Recraft":                               "#000000",
    "Reka AI":                               "#172136",
    "Reve":                                  "#ffbb00",
    "Runway":                                "#000000",
    "SK Telecom":                            "#e1002a",
    "Sapiens AI":                            "#1521a9",
    "Sarvam":                                "#807d77",
    "ServiceNow":                            "#80b6a1",
    "Skywork AI":                            "#4d5eff",
    "Sourceful":                             "#000000",
    "SpaceXAI":                              "#736cd3",
    "Stability.ai":                          "#a381ff",
    "StepFun":                               "#017aff",
    "Swiss AI Initiative":                   "#bee9fa",
    "TII UAE":                               "#6502ff",
    "Tencent":                               "#5cb9ff",
    "Thinking Machines":                     "#676767",
    "Trillion Labs":                         "#1f2120",
    "Upstage":                               "#7c59f5",
    "VectorSpaceLab":                        "#000000",
    "Video Rebirth":                         "#000000",
    "Vidu":                                  "#1fcfff",
    "Xiaomi":                                "#ff6900",
    "Z AI":                                  "#1c7ff8",
}

# Providers whose painted colour IS Artificial Analysis's, byte for byte.
AA_MIRROR_EXACT: frozenset[str] = frozenset({
    "AI21 Labs", "Allen Institute for AI", "Anthropic", "Apodex",
    "Arcee AI", "Cohere", "Deep Cogito", "IBM", "InclusionAI", "KwaiKAT",
    "LG AI Research", "LongCat", "Microsoft", "MiniMax",
    "Multiverse Computing", "Nous Research", "Perplexity", "StepFun",
    "Swiss AI Initiative", "Tencent", "Upstage", "Xiaomi",
})

# Providers that keep AA's HUE but move in lightness/chroma, because AA's own
# value is unusable on #111111 or collides on the Overview scatter.
AA_MIRROR_HUE: frozenset[str] = frozenset({
    "Amazon", "Baidu", "DeepSeek", "Google", "Inception", "Meta", "NVIDIA",
    "Nex AGI", "Reka AI", "Sapiens AI", "SpaceXAI",
})

# Providers with an AA colour that is deliberately NOT mirrored, and why.
AA_NO_HUE: dict[str, str] = {
    "OpenAI":            "AA's #1f1f1f is a neutral, not a hue; inverted for this surface",
    "Alibaba":           "collision rule — AA's orange belongs to Anthropic here",
    "Mistral":           "collision rule — AA's orange belongs to Anthropic here",
    "Kimi":              "collision rule — AA's blue belongs to Meta here",
    "Z AI":              "collision rule — AA's blue belongs to Meta here",
    "Thinking Machines": "AA paints it #676767, which reads as the grey Other bucket",
    "Sarvam":            "AA paints it #807d77, which reads as the grey Other bucket",
    "Liquid AI":         "AA paints it #000000, which is invisible on #111111",
}

SPOTLIGHT_PROVIDERS: tuple[str, ...] = (
    "Anthropic", "Meta", "OpenAI", "Alibaba", "Google",
    "NVIDIA", "Amazon", "Mistral", "DeepSeek", "SpaceXAI",
    "Kimi", "Z AI",
)

CURATED_PROVIDER_COLORS: dict[str, str] = {
    # -- spotlight ten. Seven mirror AA's hue; Alibaba and Mistral take
    #    collision colours; OpenAI is AA's neutral, inverted for this surface.
    "Anthropic":                 "#cc785c",  # AA verbatim — and the brand pin; AA's #cc785c and anthropic.com's clay are ΔE 2.3 apart
    "Meta":                      "#138df7",  # AA hue, ΔE 0.7 — 96% of AA's chroma
    "OpenAI":                    "#efefef",  # AA paints it #1f1f1f: the max-contrast NEUTRAL on white. Inverted for #111111
    "Alibaba":                   "#fb3eb2",  # collision rule — AA's orange is Anthropic's; 28 models, takes the roomier slot
    "Google":                    "#6fcd81",  # AA hue, 84% chroma. Separating from NVIDIA (18° apart) costs lightness, not colour
    "NVIDIA":                    "#a0f427",  # AA hue, 72% chroma — the light green of the pair
    "Amazon":                    "#fea33d",  # AA hue, ΔE 2.6 — 89% of AA's chroma
    "Mistral":                   "#ce1202",  # collision rule — AA's orange is Anthropic's
    "DeepSeek":                  "#274bfb",  # AA hue, ΔE 2.6 — 104% of AA's chroma
    "SpaceXAI":                  "#a2a2e8",  # AA hue, 72% chroma
    # -- secondary providers: they never share the Overview legend with each
    #    other (everything past the spotlight folds into grey "Other"), so they
    #    only need to read distinctly on the tabs that show them all.
    "Kimi":                      "#af41c3",  # AA verbatim
    "Microsoft":                 "#0078d5",  # AA verbatim
    "Cohere":                    "#d18ee2",  # AA verbatim
    "Z AI":                      "#1e710d",  # AA verbatim
    "MiniMax":                   "#eb3568",  # AA verbatim
    "InclusionAI":               "#4fb5ff",  # AA verbatim
    "Xiaomi":                    "#ff6900",  # AA verbatim
    "Baidu":                     "#2f4bec",  # AA #2436d8, lifted to 3.00:1
    "IBM":                       "#0f62fe",  # AA verbatim
    "LG AI Research":            "#df3b8a",  # AA verbatim
    "Nous Research":             "#006fa8",  # AA verbatim
    "Reka AI":                   "#546079",  # AA #172136, lifted to 2.99:1
    "AI21 Labs":                 "#d63864",  # AA verbatim
    "Allen Institute for AI":    "#f0529c",  # AA verbatim
    "Inception":                 "#47637c",  # AA #021b30, lifted to 3.01:1
    "Upstage":                   "#7c59f5",  # AA verbatim
    "Perplexity":                "#1b818e",  # AA verbatim
    "KwaiKAT":                   "#489034",  # AA verbatim
    "Deep Cogito":               "#5080ec",  # AA verbatim
    "Thinking Machines":         "#5eead4",  # AA paints it #676767 — no hue to mirror
    "Tencent":                   "#5cb9ff",  # AA verbatim
    "StepFun":                   "#017aff",  # AA verbatim
    "Arcee AI":                  "#008c8d",  # AA verbatim
    "LongCat":                   "#2adb65",  # AA verbatim
    "Sapiens AI":                "#3152d8",  # AA #1521a9, lifted to 2.99:1
    "Nex AGI":                   "#125bc7",  # AA #0351bc, lifted to 3.01:1
    "Multiverse Computing":      "#f11338",  # AA verbatim
    "Apodex":                    "#0fd9d2",  # AA verbatim
    "Celeris":                   "#fdba74",  # not in AA's catalogue
    "Sarvam":                    "#f472b6",  # AA paints it #807d77 — no hue to mirror
    "Swiss AI Initiative":       "#bee9fa",  # AA verbatim
    # Moved here from data/local_models._LOCAL_ONLY_COLORS on 2026-11-29, when
    # AA started pricing LFM3 hosted. A lab hand-picked on one tab is skipped
    # by the automatic palette, so it rendered grey on Overview. Its old
    # #38bdf8 sat dE 2.7 from Tencent; this is auto_palette.resolve() against
    # every colour on the LLM tabs (dE 10.8 from Tencent, the nearest).
    "Liquid AI":                 "#b1ccf9",  # AA paints it #000000 — no hue to mirror
}

# Every company AA lists that nobody hand-picked a colour for, coloured from
# AA's own value by the scrapers and stored in data/carried/aa_creator_colors.csv
# (see auto_palette.py). Hand-picked always wins. Without this, each company AA
# added rendered as grey "Other" until a person chose a hex for it.
AUTO_PROVIDER_COLORS: dict[str, str] = {
    name: colour for name, colour in _auto_palette.stored_colors().items()
    if name not in CURATED_PROVIDER_COLORS
}

PROVIDER_COLORS: dict[str, str] = {**AUTO_PROVIDER_COLORS, **CURATED_PROVIDER_COLORS}

DEFAULT_COLOR = "#6b7280"

# Marker shapes per provider — encodes provider identity via shape in addition
# to colour, so the "shape = provider family" claim in the Overview subtitle is
# true and colourblind readers can still separate the labs.
DEFAULT_SHAPE = "circle"

# Explicit shapes for the labs that dominate the catalogue, so their marker
# identity stays stable as the catalogue churns. Plain "circle" is reserved for
# the "Other" bucket and is deliberately unused here.
_EXPLICIT_SHAPES: dict[str, str] = {
    "Anthropic": "square",
    "OpenAI":    "diamond",
    "Google":    "triangle-up",
    "Meta":      "cross",
    "DeepSeek":  "star",
    "Mistral":   "pentagon",
    "SpaceXAI":  "hexagon",
    "Alibaba":   "triangle-down",
    "Amazon":    "diamond-tall",
    # NVIDIA is the closest colour to three other spotlight labs (OpenAI 15.7,
    # Anthropic 15.9, Alibaba 16.4), so it leans hardest on the shape channel.
    # star-triangle-up was indistinguishable from Google's triangle-up at
    # bubble sizes; hourglass shares its outline with nothing else here.
    "NVIDIA":    "hourglass",
    # Kimi held hexagon2, which is SpaceXAI's hexagon rotated — the same
    # outline at bubble sizes. Z AI had no explicit shape at all and the pool
    # was exhausted, so it fell through to DEFAULT_SHAPE "circle", the one
    # marker reserved for the grey "Other" bucket.
    "Kimi":      "bowtie",
    "Z AI":      "star-square",
    "Microsoft": "square-cross",
    "Cohere":    "circle-cross",
    # Pinned OUTSIDE the pool: added to the hand-picked palette on 2026-11-29,
    # and drawing from the pool alphabetically would have moved the shape of
    # the thirteen providers after it (LongCat through Thinking Machines).
    "Liquid AI": "octagon-open",
}

# Remaining filled symbols, assigned deterministically to every other provider
# in the palette so a new entry can never silently collide with a major lab.
_SHAPE_POOL: list[str] = [
    "hexagram", "triangle-left", "triangle-right", "diamond-wide", "octagon",
    "bowtie", "hourglass", "star-square", "star-diamond", "hexagon2",
    "triangle-ne", "triangle-se", "triangle-sw", "triangle-nw", "square-x",
    "diamond-cross", "diamond-x", "circle-x", "star-triangle-down", "x",
    "arrow-up", "arrow-down", "arrow-left", "arrow-right",
    "square-open", "diamond-open", "hexagon-open", "pentagon-open",
]


def _build_provider_shapes() -> dict[str, str]:
    # Spotlight providers must be pinned explicitly: pool assignment shifts
    # whenever an explicit shape changes, which once silently handed Kimi a
    # third triangle alongside Google's and Alibaba's.
    missing = [p for p in SPOTLIGHT_PROVIDERS if p not in _EXPLICIT_SHAPES]
    if missing:
        raise RuntimeError(f"spotlight providers need explicit shapes: {missing}")
    shapes = dict(_EXPLICIT_SHAPES)
    pool = [s for s in _SHAPE_POOL if s not in shapes.values()]
    # Hand-picked providers first, so a company AA adds never shifts the shape
    # of one already on screen.
    for name in sorted(set(CURATED_PROVIDER_COLORS) - set(shapes)):
        shapes[name] = pool.pop(0) if pool else DEFAULT_SHAPE
    for name in sorted(set(AUTO_PROVIDER_COLORS) - set(shapes)):
        shapes[name] = pool.pop(0) if pool else DEFAULT_SHAPE
    return shapes


PROVIDER_SHAPES: dict[str, str] = _build_provider_shapes()

# Every Plotly base symbol that draws a FILLED area, so the hollow "-open"
# variant can still say open weights. Left out: circle (the Other bucket's
# marker), hexagon2 and star-triangle-up (read as hexagon / triangle-up at
# bubble sizes, see _EXPLICIT_SHAPES), the line-only glyphs (asterisk, hash,
# y-*, line-*, *-thin, arrow, arrow-wide), which have no fill to empty, and the
# arrow-* heads, which at bubble size are the triangle pointing the same way
# (Sapiens AI's arrow-left beside StepFun's triangle-left, both blue).
_FILLED_SHAPES: tuple[str, ...] = (
    "square", "diamond", "triangle-up", "cross", "star", "pentagon", "hexagon",
    "triangle-down", "diamond-tall", "hourglass", "bowtie", "star-square",
    "square-cross", "circle-cross", "hexagram", "triangle-left", "triangle-right",
    "diamond-wide", "octagon", "star-diamond", "triangle-ne", "triangle-se",
    "triangle-sw", "triangle-nw", "square-x", "diamond-cross", "diamond-x",
    "circle-x", "star-triangle-down", "x",
)


def distinct_shapes(names) -> dict[str, str]:
    """A filled base symbol per provider in `names`, no two the same.

    PROVIDER_SHAPES is global and runs out: ~60 hand-picked and automatic
    companies share 38 filled symbols, the pool falls back to "circle" (the
    Other marker), and the "-open" pool entries are the same outline as their
    filled base once a chart hollows open-weight models. That was invisible
    while Overview named twelve labs; naming all of them (2026-12-01) put
    Xiaomi, Upstage and Reflection on three circles and Tencent on SpaceXAI's
    hexagon.

    `names` in legend order. Each provider keeps its usual shape when that is
    free; the rest take the first unused filled symbol, so a reshuffle reaches
    only the providers that collided, never one that already had its own.
    """
    names = [n for n in names if n != "Other"]
    out: dict[str, str] = {}
    taken: set[str] = set()
    for n in names:
        base = PROVIDER_SHAPES.get(n, DEFAULT_SHAPE).removesuffix("-open")
        if base != DEFAULT_SHAPE and base in _FILLED_SHAPES and base not in taken:
            out[n] = base
            taken.add(base)
    spare = (s for s in _FILLED_SHAPES if s not in taken)
    for n in names:
        if n not in out:
            out[n] = next(spare, DEFAULT_SHAPE)
    return out

# How many providers earn their own colour/shape/legend entry. Capped at the
# size of the validated spotlight palette: past this the colours on screen would
# no longer be a set the validator has cleared. The rest fold into "Other" — and
# a 25-entry vertical legend was taller than the plot area anyway, so Plotly
# clipped it and hid the major labs behind a scrollbar.
MAX_LEGEND_PROVIDERS = len(SPOTLIGHT_PROVIDERS)

# Bubble diameter ramp for speed. Fixed reference (not the filtered subset's
# max) so a model keeps the same size when filters change, and sqrt-scaled so
# bubble *area* tracks throughput instead of diameter exaggerating it.
BUBBLE_MIN_PX = 7.0
BUBBLE_MAX_PX = 26.0
# 400, not 900: the fastest hosted model AA times is ~380 tok/s (2026-12), so a
# 900 reference squeezed every Overview bubble into 11-19 px and size stopped
# reading as speed at all.
BUBBLE_SPEED_REF = 400.0   # tok/s mapping to BUBBLE_MAX_PX; faster models clamp

# Shared chart theme tokens
BG    = "#111111"
GRID  = "rgba(255,255,255,0.04)"
TICK  = "#999999"
AXIS  = "#aaaaaa"
FONT  = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"

# Price at or above which a bubble is drawn at its minimum size on charts that
# encode affordability. Fixed, for the same reason BUBBLE_SPEED_REF is.
BUBBLE_PRICE_REF = 20.0
# Bottom of the price bubble's log domain. The cheapest real model is $0.08;
# 0.05 keeps it just inside the scale rather than pinned at the maximum.
BUBBLE_PRICE_FLOOR = 0.05

# Local models run an order of magnitude slower than hosted APIs, so they get
# their own throughput reference.
LOCAL_SPEED_REF = 400.0

# The same fixed-reference rule for the Run Local tab's OTHER speed metric.
# Aggregate throughput at optimal concurrency runs 2-4x single-stream, so
# reusing LOCAL_SPEED_REF clamped almost every bubble to the maximum diameter
# and the size channel stopped encoding anything. 1200 keeps the median
# runnable model under the reference on the fastest preset in GPUS (RTX 5090,
# median 816 tok/s) while leaving a small machine's bubbles visible (M6 32 GB,
# median 44). Fixed for the same reason as LOCAL_SPEED_REF: a reference derived
# from the filtered frame makes a model appear to change speed when the reader
# narrows a filter.
LOCAL_THROUGHPUT_REF = 1200.0

# Ceiling for the AA Intelligence Index axis and colour ramps. Fixed so a
# model keeps the same vertical position and the same tile colour whatever the
# filter — scaling either to the filtered frame's own max made a provider's
# tile darken while its average quality rose.
QUALITY_INDEX_MAX = 70.0

# Radar axis ceilings. Fixed for the same reason: the Compare chart claims
# "normalized 0-100 across all models", so a model's profile must not change
# shape when a filter narrows the frame it is drawn from.
RADAR_SPEED_MAX    = 2500.0   # tok/s
RADAR_PRICE_MAX    = 50.0     # USD / 1M tokens
RADAR_LATENCY_MAX  = 30.0     # seconds TTFT
RADAR_CONTEXT_K_MAX = 2000.0  # thousands of tokens


# ── Shared chart helpers ──────────────────────────────────────────────────────
# Every chart that encodes a magnitude in marker size, prints a correlation, or
# shows a per-provider legend hit the same three bugs. These exist so the fix
# lives in one place rather than being re-derived per module.

def bubble_size(values, ref: float, invert: bool = False,
                log: bool = False, floor: float | None = None) -> _pd.Series:
    """Marker diameters for a magnitude, on a FIXED reference scale.

    Normalising against the plotted frame's own max means the render paths —
    which always receive a filtered frame — silently rescale every mark when the
    user narrows a filter, so a model appears to change speed or price. Values
    are clamped at ``ref`` and sqrt-scaled so bubble *area* tracks the
    magnitude instead of diameter exaggerating it.

    invert=True encodes "smaller value = bigger bubble" (affordability).

    ``log`` places the value on a log scale between ``floor`` and ``ref``, which
    is required whenever the variable spans decades. Price does: it runs
    $0.08-$40.00 with a $0.96 median, so on the linear scale 53 of 95 models sat
    within 0.43 px of each other — a 12.5x price difference rendered as no
    visible difference — while $20.00, $23.75 and $40.00 all drew at exactly the
    7.00 px floor. Speed against a 900 ref is well spread linearly (8.76-26.00
    px measured), so it stays linear and this is opt-in rather than the default.
    """
    span = BUBBLE_MAX_PX - BUBBLE_MIN_PX
    lo = float(floor) if floor else None
    if log and (lo is None or lo <= 0 or ref <= lo):
        log = False           # a degenerate domain would divide by zero

    def _one(v):
        if _pd.isna(v) or v <= 0:
            return BUBBLE_MIN_PX
        if log:
            clamped = min(max(float(v), lo), float(ref))
            frac = ((_math.log10(clamped) - _math.log10(lo))
                    / (_math.log10(float(ref)) - _math.log10(lo)))
        else:
            frac = min(float(v), ref) / ref
        if invert:
            frac = 1.0 - frac
        frac = min(1.0, max(0.0, frac))
        return BUBBLE_MIN_PX + (frac ** 0.5) * span

    return _pd.Series(values).apply(_one)


def safe_corr(x, y, min_points: int = 3) -> float | None:
    """Pearson r, or None when it would be meaningless.

    np.corrcoef returns NaN for fewer than two distinct points, and NaN passes
    an ``is not None`` guard — which is how "r = nan" ended up printed over a
    chart whenever a search narrowed to a single model.
    """
    import numpy as np

    xs, ys = _pd.Series(x).astype(float), _pd.Series(y).astype(float)
    ok = xs.notna() & ys.notna()
    xs, ys = xs[ok], ys[ok]
    if len(xs) < min_points or xs.nunique() < 2 or ys.nunique() < 2:
        return None
    try:
        r = np.corrcoef(xs, ys)[0, 1]
    except Exception:
        return None
    return float(r) if np.isfinite(r) else None


def marker_outline(width: float = 0.8) -> dict:
    """Surface-coloured rim so overlapping marks stay countable.

    Several charts specified ``color="rgba(0,0,0,0)"`` — a fully transparent
    stroke, i.e. dead config — leaving dense clusters an undifferentiated blob.
    """
    return dict(width=width, color=BG)


# ── Open vs closed weights (data/open_weights.py) ────────────────────────────
# Outside the Economics tab, HOLLOW means open weights and FILLED means closed;
# colour stays the provider and shape the provider family. Untimed models (no
# measured speed) used to be the hollow ones; they now carry a centre dot.

# Base symbols Plotly gives a "-dot" (and "-open-dot") variant: plotly 6.5.2's
# own symbol list, filtered to bases. Any other base — hourglass, bowtie, every
# "-cross" / "-x" combo, the arrows — has none, and appending "-dot" made
# go.Scatter raise ValueError (square-cross-dot for Microsoft, circle-cross-dot
# for Cohere, ...). Such an untimed model keeps its plain symbol and is told
# apart by its light rim and fixed size alone (the hover says "not yet
# measured"). Read from the installed plotly when it can be; this copy is the
# fallback, and tests pin it to plotly's list.
_DOT_BASES_FALLBACK = frozenset({
    "circle", "cross", "diamond", "diamond-tall", "diamond-wide", "hash",
    "hexagon", "hexagon2", "hexagram", "octagon", "pentagon", "square", "star",
    "star-diamond", "star-square", "star-triangle-down", "star-triangle-up",
    "triangle-down", "triangle-left", "triangle-ne", "triangle-nw",
    "triangle-right", "triangle-se", "triangle-sw", "triangle-up", "x",
})
_DOT_BASES: frozenset | None = None


def plotly_dot_bases() -> frozenset:
    """Bases s for which Plotly accepts both f"{s}-dot" and f"{s}-open-dot"."""
    global _DOT_BASES
    if _DOT_BASES is None:
        try:
            import plotly.graph_objects as _go
            vals = {v for v in _go.scatter.Marker()._get_validator("symbol").values
                    if isinstance(v, str)}
            _DOT_BASES = frozenset(v[:-4] for v in vals if v.endswith("-dot")
                                   and not v.endswith("-open-dot")
                                   and f"{v[:-4]}-open-dot" in vals)
        except Exception:  # pragma: no cover - plotly internals moved
            _DOT_BASES = _DOT_BASES_FALLBACK
    return _DOT_BASES

# Rim colour for untimed markers: on a filled "-dot" symbol Plotly draws the
# centre dot with the marker LINE colour, so the default background-coloured
# rim would make the dot invisible.
UNTIMED_RIM = "#f2f2f2"


def weights_symbol(base: str, is_open: bool, timed: bool = True) -> str:
    """The Plotly symbol for a provider's base shape, open/closed and timed.

    "square" -> "square" (closed) / "square-open" (open), plus "-dot" when the
    model's speed is not yet measured ("square-dot", "square-open-dot"). A base
    that is already "-open" is reduced to its filled form first, so hollow can
    only ever mean open weights.
    """
    s = str(base or DEFAULT_SHAPE)
    for suffix in ("-open-dot", "-dot", "-open"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    out = s + ("-open" if is_open else "")
    if not timed and s in plotly_dot_bases():
        out += "-dot"
    return out


def with_alpha(color: str, alpha: float) -> str:
    """'#rrggbb' (or '#rgb') -> 'rgba(r,g,b,alpha)'; other strings unchanged."""
    c = str(color or "").strip()
    if c.startswith("#") and len(c) in (4, 7):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        try:
            r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            return c
        return f"rgba({r},{g},{b},{alpha:g})"
    return c


# Open-weights bars (Rankings, Value Leaders): a faint fill in the provider
# colour plus a provider-colour outline — the bar-chart form of "hollow".
OPEN_BAR_FILL_ALPHA = 0.14
OPEN_BAR_LINE_WIDTH = 1.5


def bar_weights_style(colors, is_open) -> dict:
    """marker kwargs for a go.Bar whose bars may be open (hollow) or closed."""
    fills, lines, widths = [], [], []
    for c, o in zip(colors, is_open):
        if bool(o):
            fills.append(with_alpha(c, OPEN_BAR_FILL_ALPHA))
            lines.append(c)
            widths.append(OPEN_BAR_LINE_WIDTH)
        else:
            fills.append(c)
            lines.append(c)
            widths.append(0)
    return dict(color=fills, line=dict(color=lines, width=widths))


def row_is_open(df: _pd.DataFrame) -> _pd.Series:
    """True per row for open weights; self-host rows are open by construction.

    A frame that was never annotated (a test frame, an old pickle) reads as
    closed rather than raising — the charts must still draw."""
    out = (df["open_weights"].eq(True) if "open_weights" in df.columns
           else _pd.Series(False, index=df.index))
    if "self_host" in df.columns:
        out = out | df["self_host"].eq(True)
    return out


def legend_below(y: float = -0.16) -> dict:
    """Horizontal legend under the axis.

    The vertical-legend-in-a-fixed-gutter layout clipped entries behind a
    scrollbar once they outgrew the plot height, and cost the data most of the
    width on narrow viewports. Pair with CHART_MARGIN.
    """
    return dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor="rgba(255,255,255,0)",
        borderwidth=0,
        font=dict(color="#999999", size=11, family=FONT),
        itemsizing="constant",
        orientation="h",
        x=0, y=y, xanchor="left", yanchor="top",
        tracegroupgap=2,
    )


# Margin that pairs with legend_below(): the old dict(r=172) reserved a gutter
# for the vertical legend and left narrow viewports 39% of the width for data.
CHART_MARGIN = dict(l=56, r=28, t=52, b=104)


def empty_figure(message: str = "No models match these filters"):
    """A styled placeholder for a frame with nothing to plot.

    Every render path receives a user-filtered frame, so "zero rows" is a
    reachable state, not a theoretical one — and several charts either raised
    (IndexError / KeyError on an empty frame) or returned a bare go.Figure(),
    which renders as Plotly's default WHITE canvas inside a dark dashboard.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family=FONT, color="#999999", size=12),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=CHART_MARGIN,
        annotations=[dict(
            x=0.5, y=0.5, xref="paper", yref="paper",
            text=message, showarrow=False,
            font=dict(color="#666666", size=13, family=FONT),
        )],
    )
    return fig


def unique_labels(names) -> list[str]:
    """Display names guaranteed distinct.

    Charts truncate long model names for the axis, which can collapse two
    models onto one categorical value — Plotly then draws both bars in the same
    row, burying one of them where it can never be hovered. Collisions get a
    numeric suffix so every bar keeps its own row.
    """
    seen: dict[str, int] = {}
    out: list[str] = []
    for name in names:
        if name in seen:
            seen[name] += 1
            suffix = f" ({seen[name]})"
            out.append(name[: max(0, len(name) - len(suffix))] + suffix)
        else:
            seen[name] = 1
            out.append(name)
    return out


def log_ticks(lo: float, hi: float, fmt=None) -> tuple[list[float], list[str]]:
    """1-2-5 ticks across the decades spanned, with readable labels.

    A log axis carrying no explicit tickvals makes Plotly fall back to "D2"
    minor ticks, which render as a bare-mantissa run like
    "2 5 0.1 2 5 1 2 5 10 2 5 100" — the leading label reads as a value in its
    own right and misstates the axis by orders of magnitude.
    """
    import math

    if not (lo > 0 and hi > 0 and hi >= lo):
        return [], []
    fmt = fmt or (lambda v: f"{v:g}")
    vals: list[float] = []
    decade = math.floor(math.log10(lo))
    while 10 ** decade <= hi * 10:
        for mantissa in (1, 2, 5):
            v = mantissa * (10 ** decade)
            if lo / 1.6 <= v <= hi * 1.6:
                vals.append(v)
        decade += 1
    return vals, [fmt(v) for v in vals]


def spotlight_split(df: _pd.DataFrame, provider_col: str = "provider",
                    order_df: _pd.DataFrame | None = None, name_all: bool = False):
    """Split providers into their own series vs a shared "Other" bucket.

    ``name_all`` gives EVERY provider its own series, colour and legend entry
    and leaves no "Other". Overview uses it (2026-12-01, the owner's call):
    folding all but twelve labs into grey hid the newest labs' models on the
    one chart meant to show the whole market. Colours past the validated twelve
    are not cleared for all-pairs separation, so shape (PROVIDER_SHAPES) and
    the hover carry identity where two hues sit close.

    Returns ``(df, ordered_names)`` where df gains a ``display_provider``
    column. Only SPOTLIGHT_PROVIDERS get their own colour, which is what keeps
    the colours on screen a subset the palette validator has cleared for
    all-pairs separation; names are ordered densest-first so the legend leads
    with the labs a reader is looking for, and "Other" always sorts last.
    """
    out = df.copy()
    out["_canon_provider"] = out[provider_col].apply(canonical_provider)
    # `order_df` (see legend_reference): decide who is named, and in which
    # order, on a fixed reference instead of the frame on screen, so switching
    # Overview's X AXIS or narrowing a filter cannot reshuffle the legend.
    ref = out if order_df is None or order_df.empty else order_df
    counts = (ref[provider_col].apply(canonical_provider).value_counts()
              if ref is not out else out["_canon_provider"].value_counts())
    # Total order, not just value_counts' order. value_counts does not define
    # how ties break, and after dedupe the top providers genuinely tie (OpenAI
    # 8 / Google 8 / Mistral 8) — so pandas 3.x in CI and pandas 2.2.3 in the
    # browser produced DIFFERENT legend orders from identical data. The
    # pre-rendered figure and the in-browser re-render disagreed, and since the
    # worker's `ready` message triggers a re-render with no user action, legend
    # entries visibly swapped a few seconds after every page load.
    candidates = sorted(counts.index, key=lambda p: (-int(counts[p]), str(p)))
    named = (list(candidates) if name_all else
             [p for p in candidates if p in SPOTLIGHT_PROVIDERS][:MAX_LEGEND_PROVIDERS])
    named_set = set(named)
    out["display_provider"] = out["_canon_provider"].apply(
        lambda p: p if p in named_set else "Other"
    )
    ordered = [p for p in named if (out["display_provider"] == p).any()]
    if (out["display_provider"] == "Other").any():
        ordered.append("Other")
    return out, ordered


# Widest right gutter any chart may reserve for its row annotations. Four charts
# used to hard-code 130–280px AND leave 30–55% axis headroom, so the bars were
# squeezed twice and took ~43% of the width on desktop, far less on a phone.
MAX_RIGHT_GUTTER_PX = 200
# Annotations sit against the paper edge now, so the axis needs only a hair of
# headroom rather than a gutter's worth.
ANNOTATED_AXIS_HEADROOM = 1.02


def right_gutter(texts, size_px: int = 10, pad_px: int = 20) -> int:
    """Pixels to reserve for the longest right-side annotation.

    Sized from the actual strings so a chart neither clips its labels nor keeps
    a gutter it stopped needing; capped at MAX_RIGHT_GUTTER_PX so one very long
    model name cannot take the plot back.
    """
    longest = max((len(str(t)) for t in texts), default=0)
    # ceil, not int(). fit_text() floors the same arithmetic back the other way,
    # so two truncations in a row cost a character that had been paid for: a
    # 22-char label sized a 153 px gutter, which fit_text then read as room for
    # 21, and every label at the widest width came back with a needless
    # ellipsis. Rounding up here makes the pair exact.
    return int(min(MAX_RIGHT_GUTTER_PX,
                   _math.ceil(longest * size_px * 0.55) + pad_px))


def fit_text(text: str, gutter_px: int, size_px: int = 10, pad_px: int = 20) -> str:
    """Truncate to what actually fits the gutter, with an ellipsis.

    The cap means a long label would otherwise run off the canvas — clipped mid
    word by the edge, which looks like a rendering fault rather than a choice.
    """
    text = str(text)
    max_chars = max(8, int((gutter_px - pad_px) / (size_px * 0.55)))
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


# ── Direct point labels ──────────────────────────────────────────────────────
# Labels used to be "text" traces centred on their marker with a fixed 0.4-
# decade spacing rule, so on Overview a label sat on its own bubble and on its
# neighbours' (GPT-6.1 Terra's name ran through the diamond it named). They are
# now annotations offset from the marker on a small dark plate, placed by a
# greedy search in a NOMINAL desktop plot box: each candidate position is
# tried in turn and the first that stays inside the plot and clears every
# marker and every label already placed wins; a label with no free position is
# skipped (the hover still names every mark). Placement is computed in Python
# so the pre-rendered figure and the live render agree exactly.
#
# The phone transform in docs/app.js hides annotations named POINT_LABEL, the
# same way it hides text traces: at 356 px there is no room for them.
POINT_LABEL = "point-label"
LABEL_PLOT_W = 1200.0     # px: a 1440 viewport's plot area, less margins
LABEL_PLOT_H = 360.0
LABEL_CHAR_PX = 6.0       # 10 px Inter
LABEL_H_PX = 15.0


def _label_box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _boxes_hit(a, b, pad: float = 2.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0]
                or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _circle_hits_box(cx, cy, r, box) -> bool:
    nx = min(max(cx, box[0]), box[2])
    ny = min(max(cy, box[1]), box[3])
    return (cx - nx) ** 2 + (cy - ny) ** 2 < r * r


def place_point_labels(candidates, markers, x_range, y_range, x_log: bool = False,
                       color: str = "rgba(255,255,255,0.72)", max_labels: int = 8,
                       plot_w: float = LABEL_PLOT_W, plot_h: float = LABEL_PLOT_H):
    """Annotations for `candidates` [(x, y, text, marker_px)] in priority order.

    `markers` [(x, y, marker_px)] are every mark on the plot (obstacles).
    `x_range`/`y_range` are the axis ranges as Plotly stores them (exponents on
    a log axis). Returns at most `max_labels` annotation dicts; candidates with
    no free position are left out."""
    lx0, lx1 = x_range
    ly0, ly1 = y_range
    xs = (lx1 - lx0) or 1.0
    ys = (ly1 - ly0) or 1.0

    def px(x, y):
        xv = _math.log10(x) if x_log else float(x)
        return ((xv - lx0) / xs * plot_w, (ly1 - float(y)) / ys * plot_h)

    obstacles = [(*px(x, y), float(s) / 2 + 1.5) for x, y, s in markers
                 if x is not None and y is not None and (not x_log or x > 0)]
    placed, out = [], []
    for x, y, text, size in candidates:
        if len(out) >= max_labels:
            break
        if x is None or y is None or (x_log and not x > 0):
            continue
        cx, cy = px(x, y)
        w = len(str(text)) * LABEL_CHAR_PX + 8
        h = LABEL_H_PX
        gap = float(size) / 2 + 4
        offsets = [
            (0, -(gap + h / 2)),                     # above
            (gap + w / 2, 0),                        # right
            (-(gap + w / 2), 0),                     # left
            (0, gap + h / 2),                        # below
            (gap * 0.7 + w / 2, -(gap * 0.7 + h / 2)),
            (-(gap * 0.7 + w / 2), -(gap * 0.7 + h / 2)),
            (gap * 0.7 + w / 2, gap * 0.7 + h / 2),
            (-(gap * 0.7 + w / 2), gap * 0.7 + h / 2),
        ]
        for dx, dy in offsets:
            box = _label_box(cx + dx, cy + dy, w, h)
            if box[0] < 2 or box[2] > plot_w - 2 or box[1] < 2 or box[3] > plot_h - 2:
                continue
            if any(_boxes_hit(box, b) for b in placed):
                continue
            if any(_circle_hits_box(ox, oy, r, box) for ox, oy, r in obstacles):
                continue
            placed.append(box)
            out.append(dict(
                name=POINT_LABEL,
                x=_math.log10(x) if x_log else x, y=y, xref="x", yref="y",
                text=str(text), showarrow=True, arrowhead=0, arrowwidth=0.6,
                arrowcolor="rgba(255,255,255,0.25)", standoff=float(size) / 2,
                ax=round(dx), ay=round(dy), axref="pixel", ayref="pixel",
                bgcolor="rgba(17,17,17,0.82)", borderpad=2,
                font=dict(color=color, size=10, family=FONT),
            ))
            break
    return out


def legend_reference(full_df: _pd.DataFrame) -> _pd.DataFrame:
    """The frame legend membership and order are decided on: every scored
    row in the unfiltered catalogue. Shared by Overview's three X AXIS views
    so a provider keeps its colour, shape and legend slot whichever view (or
    filter) is on screen. Rows, not families, since Overview draws every
    effort tier by default (2026-12-01): the legend leads with the labs that
    put the most marks on the chart."""
    if full_df is None or full_df.empty or "quality" not in full_df.columns:
        return full_df
    return full_df[full_df["quality"] > 0]


# Top margin for charts carrying size_note(): the title line plus the note.
NOTE_MARGIN_T = 70


def rows_note(shown: int, total: int) -> str:
    """The Overview subtitle's row count, with its leading separator. "N of M"
    only when something is held back: "110 of 110 rows" repeated a number."""
    return f"  ·  {shown} rows" if shown == total else f"  ·  {shown} of {total} rows"


def size_note(size_key: str, extras=()) -> dict:
    """The one-line key above an Overview plot, right-aligned: what bubble
    size means first, then `extras` (the correlation, ...). One builder so all
    three X AXIS views put it in the same place in the same words. Named
    "note": the phone transform keeps its leading segments that fit."""
    text = "  ·  ".join([size_key, *[e for e in extras if e]])
    return dict(name="note", x=1.0, y=1.0, xref="paper", yref="paper",
                xanchor="right", yanchor="bottom", yshift=4, showarrow=False,
                align="right", text=text,
                font=dict(color="#8a8a8a", size=10, family=FONT))


# ── Text on a filled mark ────────────────────────────────────────────────────
# Bar value labels were a fixed 60%-white, which is 1.6:1 on OpenAI's light
# grey bar — unreadable — while fine on Anthropic's orange. The label colour is
# now chosen per bar from the colour actually on screen: the fill composited
# over the chart background at the bar's opacity.
TEXT_DARK = "#000000"
TEXT_LIGHT = "#ffffff"


def parse_rgba(color: str) -> tuple[float, float, float, float] | None:
    """'#rgb', '#rrggbb', 'rgb(...)' or 'rgba(...)' -> (r, g, b, a), else None."""
    c = str(color or "").strip().lower()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) != 6:
            return None
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 1.0)
        except ValueError:
            return None
    m = _re.match(r"rgba?\(([^)]*)\)", c)
    if not m:
        return None
    parts = [p.strip() for p in m.group(1).split(",")]
    try:
        r, g, b = (float(p) for p in parts[:3])
        a = float(parts[3]) if len(parts) > 3 else 1.0
    except ValueError:
        return None
    return (r, g, b, a)


def _luminance(rgb) -> float:
    def ch(v):
        v = v / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = rgb[:3]
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast_ratio(a, b) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def composite(color: str, opacity: float = 1.0, bg: str = BG) -> tuple[float, float, float]:
    """The colour a mark shows: `color` (with its own alpha) at `opacity`
    over `bg`."""
    fg = parse_rgba(color) or parse_rgba(DEFAULT_COLOR)
    back = parse_rgba(bg)
    a = max(0.0, min(1.0, fg[3] * float(opacity)))
    return tuple(fg[i] * a + back[i] * (1 - a) for i in range(3))


def text_on(color: str, opacity: float = 1.0, bg: str = BG) -> str:
    """TEXT_DARK or TEXT_LIGHT, whichever reads better on the shown colour."""
    shown = composite(color, opacity, bg)
    dark, light = parse_rgba(TEXT_DARK), parse_rgba(TEXT_LIGHT)
    return TEXT_DARK if contrast_ratio(shown, dark) > contrast_ratio(shown, light) else TEXT_LIGHT


def empty_state_figure(title: str, headline: str, hint: str = "", height: int = 320):
    """The Budget tab's empty state, for every chart that can filter to
    nothing: the chart's own title, what matched nothing, and what to change.
    Axes are hidden — a bare grid reads as "broken", not "no match"."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(
        text=(plot_text(headline)
              + (f"<br><span style='font-size:12px;color:#777777'>{plot_text(hint)}</span>"
                 if hint else "")),
        showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
        font=dict(size=15, family=FONT, color="#999999"), align="center",
    )
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=52, b=36), height=height, showlegend=False,
        title=dict(text=title, font=dict(size=15, color="#f2f2f2", family=FONT, weight=600),
                   x=0.0, xanchor="left", pad=dict(l=20, t=16)),
    )
    return fig


# Plot-area widths the bar label placement assumes: a 1440 desktop card and a
# 390 px phone (docs/app.js applies layout.meta.narrow below PHONE_PX = 600).
BAR_PLOT_PX_DESKTOP = 900.0
BAR_PLOT_PX_PHONE = 140.0
PHONE_PX = 600


def bar_text_positions(values, texts, axis_max: float, plot_px: float) -> list[str]:
    """"inside" where the bar is long enough to hold its label at 11 px,
    else "outside". Plotly's own "auto" shrank a label that did not fit to
    ~5 px ($8.00 on a short phone bar) instead of moving it out; deciding here
    keeps every label full size and the anchor predictable."""
    hi = float(axis_max) if axis_max and axis_max > 0 else 1.0
    out = []
    for v, t in zip(values, texts):
        try:
            px = max(0.0, float(v)) / hi * plot_px
        except (TypeError, ValueError):
            px = 0.0
        out.append("inside" if px >= len(str(t)) * 6.6 + 10 else "outside")
    return out
