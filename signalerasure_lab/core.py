"""Exact checks of the headline numbers in arXiv:2612.43177.

Source read: abstract only ("Bits Are Cheap, Dimensions Are Not: Compression
Hurts Language Models by Erasing Their Own Signal", Yingwei Song, Kelly Peng,
Huanrui Yang; submitted 27 Dec 2026). This lab does not reproduce the original
experiments; it formalises what the published numbers imply, bound, or leave
open. Reported percentages are treated as exact Fractions; the Gaussian
Lloyd-Max calculations are labelled toys (floats) that test internal
consistency of the abstract's own numbers.
"""
from fractions import Fraction
import math

F = Fraction

# --- numbers stated in the abstract ---------------------------------------
MSE_INCREASE = F(16, 100)          # scaling up 1-bit state: MSE +16%
KL_CUT = F(48, 100)                # ... while cutting output KL by up to 48%
DAMAGE_RATIO = (F(55, 10), F(117, 10))   # dropping PCs vs noise: 5.5-11.7x
ERASURE = {"3bit": F(3, 100), "1bit": F(36, 100), "drop_dim": F(1)}
COMPRESSORS, LLMS, DEPTHS, DOMAINS = 23, 5, 3, 2
SETTINGS = 460
REPRO_WITHIN = F(96, 100)          # synthetic perturbation: KL within 1.5x
REPRO_MAGNITUDE = F(36, 100)       # error magnitude alone
DIRECTION = (15, 15)               # scaling direction predicted 15/15
NEURON_DAMAGE = (F(76, 100), F(91, 100))  # excess damage via ~20% neurons
NEURON_ACTIVE = F(20, 100)
PENALTY_LLMS = 19                  # erasure penalty holds across 19 LLMs
SIZE_RANGE_B = (F(4, 10), F(15))   # 0.4B-15B
KV = {  # pooled GSM8K+HumanEval accuracy %, before -> after fix
    "1bit": (F(283, 10), F(484, 10)),
    "1.5bit": (F(529, 10), F(63)),
}
KV_UNCOMPRESSED = F(675, 10)


def wilson(k, n, z=1.959963984540054):
    """Wilson 95% interval for a proportion (floats)."""
    if n == 0:
        raise ValueError("n must be positive")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def census():
    """The 460 settings are exactly 2/3 of the full factorial grid."""
    full = COMPRESSORS * LLMS * DEPTHS * DOMAINS
    return {
        "full_factorial": full,
        "reported": SETTINGS,
        "fraction_of_full": F(SETTINGS, full),
        "per_compressor": F(SETTINGS, COMPRESSORS),
        "per_llm": F(SETTINGS, LLMS),
        "per_depth": F(SETTINGS, DEPTHS),
        "per_domain": F(SETTINGS, DOMAINS),
    }


def erasure_axis():
    """Retained signal and the rescale factor that would undo attenuation."""
    out = {}
    for name, a in ERASURE.items():
        out[name] = {
            "erasure": a,
            "retained": 1 - a,
            "rescale_to_undo": None if a == 1 else 1 / (1 - a),
        }
    out["ratio_1bit_over_3bit"] = ERASURE["1bit"] / ERASURE["3bit"]
    out["ratio_drop_over_1bit"] = ERASURE["drop_dim"] / ERASURE["1bit"]
    out["ratio_drop_over_3bit"] = ERASURE["drop_dim"] / ERASURE["3bit"]
    return out


def _phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def _Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def lloyd_max_gaussian(bits, iters=200):
    """Toy: Lloyd-Max quantizer for a unit Gaussian (floats).

    For a centroid quantizer E[x*xhat] = E[xhat^2] = 1 - MSE, so the
    erasure coefficient a in xhat = (1-a)x + n (n uncorrelated) equals the
    normalised MSE exactly. This checks the abstract's 36% / 3% figures.
    """
    levels = [(-1 + 2 * i / (2 ** bits - 1)) * 2.0 for i in range(2 ** bits)]
    for _ in range(iters):
        bounds = [float("-inf")] + [(levels[i] + levels[i + 1]) / 2
                                     for i in range(len(levels) - 1)] + [float("inf")]
        new = []
        for i in range(len(levels)):
            lo, hi = bounds[i], bounds[i + 1]
            mass = _Phi(hi) - _Phi(lo)
            moment = (_phi(lo) if lo != float("-inf") else 0.0) - \
                     (_phi(hi) if hi != float("inf") else 0.0)
            new.append(moment / mass)
        if max(abs(a - b) for a, b in zip(new, levels)) < 1e-14:
            levels = new
            break
        levels = new
    bounds = [float("-inf")] + [(levels[i] + levels[i + 1]) / 2
                                 for i in range(len(levels) - 1)] + [float("inf")]
    exhat2 = sum(levels[i] ** 2 * (_Phi(bounds[i + 1]) - _Phi(bounds[i]))
                 for i in range(len(levels)))
    mse = 1 - exhat2
    return {"levels": levels, "mse": mse, "erasure": mse, "retained": exhat2}


def scaling_toy():
    """Toy consistency check of '+16% MSE, -48% KL' under a Gaussian model.

    1-bit Lloyd-Max: retained = 2/pi, a = 1 - 2/pi, noise var = retained -
    retained^2. Find the upscale s that raises MSE by exactly 16%, then the
    erasure-penalty weight w in harm = w*a^2 + noise_var that makes KL fall
    by 48%. Compare w with the abstract's 5.5-11.7x damage ratio.
    """
    retained = 2 / math.pi
    a = 1 - retained
    noise = retained - retained ** 2
    mse0 = a
    target = mse0 * (1 + float(MSE_INCREASE))
    disc = (2 * retained) ** 2 - 4 * retained * (1 - target)
    s = (2 * retained + math.sqrt(disc)) / (2 * retained)
    a_resid = 1 - s * retained
    kl_ratio = 1 - float(KL_CUT)
    w = (s * s * noise - kl_ratio * noise) / (kl_ratio * a * a - a_resid ** 2)
    s_full = 1 / retained
    mse_full = 1 - 2 * s_full * retained + s_full ** 2 * retained
    return {
        "a": a, "noise_var": noise, "mse0": mse0,
        "s_for_plus16_mse": s, "residual_erasure": a_resid,
        "implied_w": w,
        "w_in_damage_range": float(DAMAGE_RATIO[0]) <= w <= float(DAMAGE_RATIO[1]),
        "s_full_undo": s_full, "mse_full_undo_ratio": mse_full / mse0,
    }


def damage_ratio():
    lo, hi = DAMAGE_RATIO
    return {"lo": lo, "hi": hi, "width_ratio": hi / lo,
            "geometric_mean": math.sqrt(float(lo * hi))}


def _counts_rounding_to(pct, n, half_width=F(1, 2)):
    """Counts k with 100*k/n in [pct-half_width, pct+half_width).
    half_width is 1/2 for integer percents, 1/20 for one-decimal percents."""
    lo = (pct - half_width) * n / 100
    hi = (pct + half_width) * n / 100
    return [k for k in range(n + 1) if lo <= k < hi]


def reproduction():
    """96% vs 36% of 460 settings: which counts are even possible?"""
    within = _counts_rounding_to(F(96), SETTINGS)
    magnitude = _counts_rounding_to(F(36), SETTINGS)
    return {
        "within_counts": within,
        "magnitude_counts": magnitude,
        "gap_points": (REPRO_WITHIN - REPRO_MAGNITUDE) * 100,
        "ratio": REPRO_WITHIN / REPRO_MAGNITUDE,
        "wilson_within_mid": wilson(within[len(within) // 2], SETTINGS),
        "wilson_magnitude_mid": wilson(magnitude[len(magnitude) // 2], SETTINGS),
    }


def direction():
    """15/15 scaling-direction predictions: how strong is perfection?"""
    k, n = DIRECTION
    return {
        "coin_flip_p": F(1, 2 ** n),
        "clopper_pearson_lower_95": 0.05 ** (1 / n),
        "wilson": wilson(k, n),
        "n_for_lower_above_90": math.floor(math.log(0.05) / math.log(0.90)) + 1,
        "n_for_lower_above_95": math.floor(math.log(0.05) / math.log(0.95)) + 1,
    }


def neuron_concentration():
    """76-91% of excess damage through ~20% of neurons."""
    out = {}
    for label, share in zip(("lo", "hi"), NEURON_DAMAGE):
        active_per = share / NEURON_ACTIVE
        inactive_per = (1 - share) / (1 - NEURON_ACTIVE)
        out[label] = {
            "damage_share": share,
            "enrichment_vs_uniform": active_per,
            "per_neuron_active_over_inactive": active_per / inactive_per,
        }
    return out


def kv_cache():
    """Sub-2-bit KV-cache recovery vs the 67.5% uncompressed ceiling."""
    out = {}
    for name, (before, after) in KV.items():
        bits = F(1) if name == "1bit" else F(3, 2)
        out[name] = {
            "gain_points": after - before,
            "gap_before": KV_UNCOMPRESSED - before,
            "gap_after": KV_UNCOMPRESSED - after,
            "gap_closed": (after - before) / (KV_UNCOMPRESSED - before),
            "relative_gain": (after - before) / before,
            "odds_ratio": (after / (100 - after)) / (before / (100 - before)),
            "retained_vs_uncompressed": after / KV_UNCOMPRESSED,
            "memory_vs_fp16": F(16) / bits,
        }
    return out


def kv_denominator_check(n=1483):
    """Toy: are the five KV percentages consistent with pooling by problem
    over GSM8K test (1319) + HumanEval (164) = 1483? The abstract does not
    state splits, model count, or pooling weights, so this is a consistency
    check only, never proof of the denominator."""
    pcts = [KV["1bit"][0], KV["1bit"][1], KV["1.5bit"][0], KV["1.5bit"][1],
            KV_UNCOMPRESSED]
    rows = [{"pct": p, "counts": _counts_rounding_to(p, n, F(1, 20))}
            for p in pcts]
    return {"n": n, "rows": rows,
            "all_consistent": all(r["counts"] for r in rows)}


def model_range():
    lo, hi = SIZE_RANGE_B
    return {"size_ratio": hi / lo, "penalty_llms": PENALTY_LLMS,
            "grid_llms": LLMS}
