"""Print the seven analysis tables for signalerasure-lab v0.1.0."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from signalerasure_lab.core import (  # noqa: E402
    census, erasure_axis, lloyd_max_gaussian, scaling_toy, damage_ratio,
    reproduction, direction, neuron_concentration, kv_cache,
    kv_denominator_check, model_range,
)


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


print("== 1. Census: 460 settings vs full factorial ==")
c = census()
print(f"full grid 23x5x3x2 = {c['full_factorial']}, reported {c['reported']} "
      f"= {c['fraction_of_full']} of full; per compressor {c['per_compressor']}, "
      f"per LLM {c['per_llm']}, per depth {c['per_depth']}, "
      f"per domain {c['per_domain']}")

print("\n== 2. Erasure axis ==")
a = erasure_axis()
for name in ("3bit", "1bit", "drop_dim"):
    row = a[name]
    print(f"{name}: erasure {pct(row['erasure'])}, retained "
          f"{pct(row['retained'])}, rescale to undo {row['rescale_to_undo']}")
print(f"ratios: 1bit/3bit {a['ratio_1bit_over_3bit']}x, "
      f"drop/1bit {float(a['ratio_drop_over_1bit']):.3f}x, "
      f"drop/3bit {float(a['ratio_drop_over_3bit']):.2f}x")

print("\n== 3. Toy: Gaussian Lloyd-Max erasure = normalised MSE ==")
for bits in (1, 2, 3, 4):
    r = lloyd_max_gaussian(bits)
    print(f"{bits}-bit: erasure {r['erasure'] * 100:.2f}% "
          f"(abstract: 36% at 1 bit, 3% at 3 bit)")

print("\n== 4. Toy: +16% MSE / -48% KL implied erasure weight ==")
t = scaling_toy()
d = damage_ratio()
print(f"upscale s = {t['s_for_plus16_mse']:.4f}, residual erasure "
      f"{t['residual_erasure'] * 100:.2f}%, implied w = {t['implied_w']:.3f} "
      f"(damage ratio range {float(d['lo'])}-{float(d['hi'])}x, "
      f"inside: {t['w_in_damage_range']})")
print(f"full undo s = pi/2 = {t['s_full_undo']:.4f} would raise MSE "
      f"{t['mse_full_undo_ratio']:.4f}x, not 1.16x")

print("\n== 5. KL reproduction 96% vs 36% of 460; direction 15/15 ==")
r = reproduction()
print(f"counts consistent: within-1.5x {r['within_counts']}, "
      f"magnitude-only {r['magnitude_counts']}; gap {r['gap_points']} points, "
      f"ratio {float(r['ratio']):.3f}x")
print(f"Wilson mid: within [{r['wilson_within_mid'][0]:.3f}, "
      f"{r['wilson_within_mid'][1]:.3f}], magnitude "
      f"[{r['wilson_magnitude_mid'][0]:.3f}, {r['wilson_magnitude_mid'][1]:.3f}]")
di = direction()
print(f"15/15 direction: coin-flip p = {float(di['coin_flip_p']):.2e}, "
      f"CP lower 95% = {di['clopper_pearson_lower_95']:.3f}; perfect runs "
      f"needed for lower >90%: {di['n_for_lower_above_90']}, "
      f">95%: {di['n_for_lower_above_95']}")

print("\n== 6. Neuron concentration ==")
n = neuron_concentration()
for label in ("lo", "hi"):
    row = n[label]
    print(f"damage share {pct(row['damage_share'])} via 20% neurons: "
          f"enrichment {float(row['enrichment_vs_uniform']):.2f}x uniform, "
          f"per-neuron active/inactive "
          f"{float(row['per_neuron_active_over_inactive']):.2f}x")

print("\n== 7. KV-cache recovery ==")
k = kv_cache()
for name in ("1bit", "1.5bit"):
    row = k[name]
    print(f"{name}: +{float(row['gain_points']):.1f} points, gap closed "
          f"{pct(row['gap_closed'])}, OR {float(row['odds_ratio']):.3f}, "
          f"retained {pct(row['retained_vs_uncompressed'])} of uncompressed, "
          f"memory {float(row['memory_vs_fp16']):.2f}x smaller than FP16")
dc = kv_denominator_check()
print(f"denominator toy n={dc['n']} (1319+164): counts "
      f"{[row['counts'] for row in dc['rows']]}, "
      f"all consistent: {dc['all_consistent']}")
m = model_range()
print(f"penalty across {m['penalty_llms']} LLMs, size ratio "
      f"{float(m['size_ratio']):.1f}x (0.4B-15B); grid LLMs {m['grid_llms']}")
