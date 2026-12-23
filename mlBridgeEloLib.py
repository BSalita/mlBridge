"""Matchpoint Elo ratings of pairs and players.

These functions lived in mlBridgeAugmentLib, which still offers the public names.
They have their own file because steps 3a and 3c of the ACBL pipeline hash the
whole of mlBridgeAugmentLib.py to decide whether their stored results are still
good. Neither step computes Elo ratings, but every edit to the rating code used
to start both over (about 3 hours). A step that starts to use this module must
add it to its fingerprint.
"""

import threading
import time
import warnings
from typing import List, Tuple

import numpy as np
import polars as pl

from mlBridge.logging_config import setup_logger

logger = setup_logger(__name__)


# -------------------------------
# Elo rating: stratum-mixed field K-dampening
# -------------------------------
# Anchors are expressed as ratios of per-board same-direction Elo stdev to
# the GLOBAL same-direction Elo stdev, so they auto-scale as the rating
# distribution widens. Derived empirically from
# src/acbl/acbl_analyze_field_stdev.py over the ACBL club Elo dataset
# (~5.4M boards): median ratio ~0.8, p95 ~1.3.
STRATUM_DAMPENING_LOW_RATIO = 0.8     # full K up to this ratio
STRATUM_DAMPENING_HIGH_RATIO = 1.3    # K reduced to k_min at this ratio
STRATUM_DAMPENING_K_MIN = 0.25        # floor on the K multiplier
# When the global stdev seed is unavailable (e.g., first ever run or the
# caller can't supply one), fall back to this Elo-units value. Picked from
# acbl_analyze_field_stdev.py: post-recompute global stdev observed at ~45
# (tournament + club), so 50 gives K-dampening realistic anchors out of the
# box without any caller-side seeding.
STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV = 50.0


# -------------------------------
# Field-strength K-dampening (anchors)
# -------------------------------
# A second K-dampening factor that down-weights Elo gains earned in
# below-population-mean fields. The structural failure mode this fixes:
# pure-Elo math gives the SAME credit for "score 60% in a 3-table novice
# club" as for "score 60% in a regional Open pair event" because both are
# 10 percentage points above the field's own average — but the absolute
# skill demonstrated is very different. Without this term, a player who
# consistently wins in a weak local field accumulates Elo at the same rate
# as a player winning in a strong field. Documented in the "Zubatch case"
# (top ACBL club Elo with rank-35K DD-Tricks-Diff).
#
# Anchors are in z-score units against the population mean (initial_rating)
# and global stdev. The same global stdev seed used by stratum dampening
# (see _global_stdev_seed) doubles as the z-score denominator here.
FIELD_STRENGTH_Z_FULL = 0.0     # full K at population mean (z >= 0)
FIELD_STRENGTH_Z_FLOOR = -2.0   # k_min at this many sigmas below population mean
FIELD_STRENGTH_K_MIN = 0.25     # floor on the K multiplier


# -------------------------------
# Event MP-limit (ACBL strata) K-scale
# -------------------------------
# Separate from ``_stratum_scale`` (field-Elo mix / stdev dampening). This
# multiplies K by how important the *event entry limit* is: Open / unlimited
# games are the skill signal we trust; restricted flights (0-299, NLM, …)
# move ratings far less so they cannot dominate Open results.
#
# ``strata_bucket`` is written by acbl_elo_ratings_create.py from club
# ``mpLimits`` / tournament ``mp_limit``. Missing column → scale 1.0
# (non-ACBL callers unchanged).
#
# Combined effective K:
#   K_eff = K_base * boost * section_scale * stratum_scale
#           * field_strength_scale * event_mp_limit_scale
EVENT_MP_LIMIT_K_SCALE = {
    "open": 1.00,
    "0-1500": 0.50,
    "0-749": 0.35,
    "0-499-nlm": 0.25,
    "0-299": 0.15,
    "other-restricted": 0.20,
}
EVENT_MP_LIMIT_K_SCALE_DEFAULT = 1.0  # unknown / missing bucket


def _event_mp_limit_k_scale(bucket: object) -> float:
    """K multiplier for an ACBL event ``strata_bucket`` (Open ≫ restricted)."""
    if bucket is None:
        return EVENT_MP_LIMIT_K_SCALE_DEFAULT
    key = str(bucket).strip().lower()
    if not key or key == "nan":
        return EVENT_MP_LIMIT_K_SCALE_DEFAULT
    return float(EVENT_MP_LIMIT_K_SCALE.get(key, EVENT_MP_LIMIT_K_SCALE_DEFAULT))


def _event_mp_limit_scale_array(df_sorted: pl.DataFrame, n_rows: int) -> np.ndarray:
    """Per-row event-MP-limit K scales; ones if ``strata_bucket`` is absent."""
    if "strata_bucket" not in df_sorted.columns or n_rows == 0:
        return np.ones(n_rows, dtype=np.float32)
    buckets = df_sorted.get_column("strata_bucket")
    # One lookup per distinct bucket, then broadcast to rows.
    keys = buckets.drop_nulls().unique()
    vals = pl.Series([_event_mp_limit_k_scale(b) for b in keys.to_list()], dtype=pl.Float32)
    out = buckets.replace_strict(keys, vals, return_dtype=pl.Float32)
    out = out.fill_null(_event_mp_limit_k_scale(None))
    return out.to_numpy().astype(np.float32, copy=False)


def _stratum_scale(ratio: float) -> float:
    """K-dampening multiplier in [k_min, 1.0] given a stdev ratio.

    Boards whose same-direction field-Elo stdev is at or below the global
    median ratio get full K. As the ratio rises toward the high anchor the
    multiplier decays linearly to ``STRATUM_DAMPENING_K_MIN``. Used by the
    field-relative Elo update to down-weight stratum-mixed events.
    """
    low = STRATUM_DAMPENING_LOW_RATIO
    high = STRATUM_DAMPENING_HIGH_RATIO
    k_min = STRATUM_DAMPENING_K_MIN
    if not np.isfinite(ratio) or ratio <= low:
        return 1.0
    if ratio >= high:
        return k_min
    return 1.0 - (ratio - low) / (high - low) * (1.0 - k_min)


def _field_strength_scale(z: float) -> float:
    """K-dampening multiplier in [k_min, 1.0] given a field-mean z-score.

    ``z = (mean_field_rating - population_mean) / global_stdev``.

    Boards whose same-direction field MEAN is at or above the population
    mean (z >= 0) get full K — they're competitive fields and the existing
    field-relative expectation already adjusts the expected score. As the
    field-mean drifts below the population mean the multiplier decays
    linearly to ``FIELD_STRENGTH_K_MIN`` by ``FIELD_STRENGTH_Z_FLOOR``,
    capping the maximum Elo gain a weak-field player can accumulate per
    board even if they routinely score above their own (weak) field.

    Combined with :func:`_stratum_scale` and :func:`_event_mp_limit_k_scale`,
    the effective K per board is::

        K_eff = K_base * boost * section_scale * stratum_scale
                * field_strength_scale * event_mp_limit_scale

    so a board that is stratum-mixed AND in a weak field AND in a restricted
    MP-limit event gets the product of those dampening factors.
    """
    z_full = FIELD_STRENGTH_Z_FULL
    z_floor = FIELD_STRENGTH_Z_FLOOR
    k_min = FIELD_STRENGTH_K_MIN
    # Handle NaN (degenerate input) before the comparisons; without this the
    # bare `if z >= z_full` returns False for NaN and we'd silently floor.
    if np.isnan(z):
        return 1.0
    if z >= z_full:
        return 1.0
    if z <= z_floor:
        return k_min
    return k_min + (1.0 - k_min) * (z - z_floor) / (z_full - z_floor)


def _global_stdev_seed(df_sorted: pl.DataFrame, col: str) -> float:
    """Compute the global stdev of an existing Elo Before column as a seed.

    Used by the field-relative Elo computation to normalize per-board field
    stdev into a scale-free ratio for K-dampening (option (i) "two-pass":
    pre-pass on the current parquet's Before values seeds the ratio; the next
    recompute will derive a tighter seed from its own output if desired).

    Returns ``STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV`` if the column is
    missing or its valid (non-NaN, non-null) population stdev is ≤ 0.
    """
    if col not in df_sorted.columns:
        return STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV
    try:
        v = (
            df_sorted.lazy()
            .select(pl.col(col).drop_nulls().drop_nans().std(ddof=0).alias("sd"))
            .collect()
            .item()
        )
    except Exception:
        return STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV
    if v is None or not np.isfinite(v) or v <= 0.0:
        return STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV
    return float(v)


def pair_key_expr(a: str, b: str) -> pl.Expr:
    """Partnership key 'low-high' of two player-id columns, compared as strings.

    Null unless both ids are known and differ: min/max would otherwise pair a known player with
    themself when the partner has no id, and ACBL has a few rows with one number on both seats.
    """
    x = pl.col(a).cast(pl.Utf8)
    y = pl.col(b).cast(pl.Utf8)
    return (
        pl.when(x.is_null() | y.is_null() | (x == y))
        .then(pl.lit(None, dtype=pl.Utf8))
        .otherwise(pl.concat_str([pl.min_horizontal(x, y), pl.lit("-"), pl.max_horizontal(x, y)]))
    )


# -------------------------------
# Elo kernels (numba when installed, plain Python otherwise)
# -------------------------------
# The per-session loops of the pair and player Elo functions. They run on
# dense integer ids and must give the same numbers as the older dict-based
# loops, so the float32/float64 steps are written out explicitly:
# - ratings, snapshots, field sums and stdevs are float32 (the field sum
#   uses numpy's pairwise float32 summation order);
# - expected scores, K factors and session deltas are float64;
# - a session delta is rounded to float32 before it is added to the rating.
# _elo_ensure_jit() swaps these names for numba-compiled versions on first
# use, so importing this module does not import numba.


def _elo_block_sum_f32(a, start, n):
    """numpy's float32 sum of a block of n <= 128 values (8 accumulators)."""
    if n < 8:
        res = np.float32(0.0)
        for i in range(start, start + n):
            res += a[i]
        return res
    r0 = a[start]
    r1 = a[start + 1]
    r2 = a[start + 2]
    r3 = a[start + 3]
    r4 = a[start + 4]
    r5 = a[start + 5]
    r6 = a[start + 6]
    r7 = a[start + 7]
    i = 8
    lim = n - (n % 8)
    while i < lim:
        j = start + i
        r0 += a[j]
        r1 += a[j + 1]
        r2 += a[j + 2]
        r3 += a[j + 3]
        r4 += a[j + 4]
        r5 += a[j + 5]
        r6 += a[j + 6]
        r7 += a[j + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[start + i]
        i += 1
    return res


def _elo_pairwise_sum_f32(a, start, n):
    """float32 sum of a[start:start+n] in the same order as numpy's a.sum().

    numpy splits n > 128 into halves (left size a multiple of 8) and adds
    the two partial sums. Done with an explicit stack: numba cannot cache
    recursive functions.
    """
    if n <= 128:
        return _elo_block_sum_f32(a, start, n)
    st_start = np.empty(256, dtype=np.int64)
    st_n = np.empty(256, dtype=np.int64)
    st_done = np.empty(256, dtype=np.int64)
    vals = np.empty(256, dtype=np.float32)
    top = 0
    nv = 0
    st_start[0] = start
    st_n[0] = n
    st_done[0] = 0
    top = 1
    while top > 0:
        top -= 1
        s = st_start[top]
        m = st_n[top]
        if m <= 128:
            vals[nv] = _elo_block_sum_f32(a, s, m)
            nv += 1
        elif st_done[top] == 0:
            m2 = m // 2
            m2 -= m2 % 8
            st_done[top] = 1
            top += 1
            st_start[top] = s + m2
            st_n[top] = m - m2
            st_done[top] = 0
            top += 1
            st_start[top] = s
            st_n[top] = m2
            st_done[top] = 0
            top += 1
        else:
            right = vals[nv - 1]
            left = vals[nv - 2]
            nv -= 2
            vals[nv] = left + right
            nv += 1
    return vals[0]


def _elo_stratum_scale_k(ratio, low, high, k_min):
    """Same as _stratum_scale, with the anchors passed in."""
    if not np.isfinite(ratio) or ratio <= low:
        return 1.0
    if ratio >= high:
        return k_min
    return 1.0 - (ratio - low) / (high - low) * (1.0 - k_min)


def _elo_field_strength_scale_k(z, z_full, z_floor, k_min):
    """Same as _field_strength_scale, with the anchors passed in."""
    if np.isnan(z):
        return 1.0
    if z >= z_full:
        return 1.0
    if z <= z_floor:
        return k_min
    return k_min + (1.0 - k_min) * (z - z_floor) / (z_full - z_floor)


def _elo_board_field(buf, n, tmp, initial_rating, global_stdev, anchors):
    """Field sum, mean, stdev and the two K-dampening scales for one board."""
    total = np.float64(_elo_pairwise_sum_f32(buf, 0, n))
    if n >= 2:
        mean = total / n
        mean32 = np.float32(mean)
        for k in range(n):
            d = buf[k] - mean32
            tmp[k] = d * d
        stdev = np.float64(np.sqrt(_elo_pairwise_sum_f32(tmp, 0, n) / np.float32(n)))
        stratum = _elo_stratum_scale_k(stdev / global_stdev, anchors[0], anchors[1], anchors[2])
        z = (mean - initial_rating) / global_stdev
        strength = _elo_field_strength_scale_k(z, anchors[3], anchors[4], anchors[5])
    else:
        mean = np.float64(buf[0])
        stdev = 0.0
        stratum = 1.0
        strength = 1.0
    return total, mean, stdev, stratum, strength


def _elo_score(pct, i, skip_nan, score_amplifier):
    """NS score for row i, or -1.0 when the row must not update ratings."""
    s = np.float64(pct[i])
    # NaN Pct rows are skipped (skip_nan is always True; see _elo_pct_array).
    if skip_nan and np.isnan(s):
        return -1.0
    # Corrupt percentages are skipped, not clamped. NaN falls through.
    if s < 0.0 or s > 1.0:
        return -1.0
    if score_amplifier != 1.0:
        s = 0.5 + score_amplifier * (s - 0.5)
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
    return s


def _elo_mark(idx, sess_no, mark, part, n_part, delta, bcount):
    """Add idx to this session's participants once; returns the new count."""
    if mark[idx] != sess_no:
        mark[idx] = sess_no
        part[n_part] = idx
        delta[idx] = 0.0
        bcount[idx] = 0
        return n_part + 1
    return n_part


def _elo_commit(part, n_part, ratings, delta, bcount, boards_played, n_sessions,
                seen, use_seen, code, n_codes, null_idx, initial_rating,
                min_rating, max_rating):
    """End of session: add deltas with the hard clamp, count boards and sessions."""
    for p in range(n_part):
        idx = part[p]
        new_r = ratings[idx] + np.float32(delta[idx])
        if new_r < min_rating:
            ratings[idx] = min_rating
        elif new_r > max_rating:
            ratings[idx] = max_rating
        else:
            ratings[idx] = new_r
        boards_played[idx] += bcount[idx]
        if bcount[idx] > 0:
            if use_seen:
                key = np.int64(idx) * n_codes + code
                if key not in seen:
                    seen.add(key)
                    n_sessions[idx] += 1
            else:
                n_sessions[idx] += 1
    # The null-id slot never learns (see the pair function).
    if null_idx >= 0:
        ratings[null_idx] = initial_rating
        boards_played[null_idx] = 0
        n_sessions[null_idx] = 0


def _elo_pair_kernel(
    proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes,
    board, ns_idx, ew_idx, pct, skip_nan, scale, emp,
    n_ns, n_ew, null_ns, null_ew, max_len,
    initial_rating, k_base, provisional_boost_until, elo_scale, score_amplifier,
    min_rating, max_rating, gsd_ns, gsd_ew, anchors,
    r_ns_before, r_ew_before, e_ns_out, e_ew_out, r_ns_after, r_ew_after,
    n_ns_out, n_ew_out, delta_before, delta_after,
    sd_ns_out, sd_ew_out, mean_ns_out, mean_ew_out,
):
    ratings_ns = np.full(n_ns, initial_rating, dtype=np.float32)
    ratings_ew = np.full(n_ew, initial_rating, dtype=np.float32)
    bp_ns = np.zeros(n_ns, dtype=np.int32)
    bp_ew = np.zeros(n_ew, dtype=np.int32)
    ns_sessions = np.zeros(n_ns, dtype=np.int32)
    ew_sessions = np.zeros(n_ew, dtype=np.int32)
    delta_ns = np.zeros(n_ns, dtype=np.float64)
    delta_ew = np.zeros(n_ew, dtype=np.float64)
    bc_ns = np.zeros(n_ns, dtype=np.int32)
    bc_ew = np.zeros(n_ew, dtype=np.int32)
    mark_ns = np.full(n_ns, -1, dtype=np.int64)
    mark_ew = np.full(n_ew, -1, dtype=np.int64)
    part_ns = np.zeros(n_ns, dtype=np.int64)
    part_ew = np.zeros(n_ew, dtype=np.int64)
    buf_ns = np.zeros(max_len, dtype=np.float32)
    buf_ew = np.zeros(max_len, dtype=np.float32)
    tmp = np.zeros(max_len, dtype=np.float32)
    seen_ns = {np.int64(-1)}
    seen_ew = {np.int64(-1)}

    for s in range(sess_starts.shape[0]):
        s_start = sess_starts[s]
        s_end = sess_ends[s]
        # Ratings do not change inside a session, so they are the snapshot.
        np_ns = 0
        np_ew = 0
        for q in range(s_start, s_end):
            i = proc_order[q]
            np_ns = _elo_mark(ns_idx[i], s, mark_ns, part_ns, np_ns, delta_ns, bc_ns)
            np_ew = _elo_mark(ew_idx[i], s, mark_ew, part_ew, np_ew, delta_ew, bc_ew)

        b_s = s_start
        while b_s < s_end:
            b_e = b_s + 1
            while b_e < s_end and board[proc_order[b_e]] == board[proc_order[b_e - 1]]:
                b_e += 1
            n_board = b_e - b_s
            for off in range(n_board):
                i = proc_order[b_s + off]
                buf_ns[off] = ratings_ns[ns_idx[i]]
                buf_ew[off] = ratings_ew[ew_idx[i]]
            sum_ns, mean_ns, sd_ns, st_ns, fs_ns = _elo_board_field(buf_ns, n_board, tmp, initial_rating, gsd_ns, anchors)
            sum_ew, mean_ew, sd_ew, st_ew, fs_ew = _elo_board_field(buf_ew, n_board, tmp, initial_rating, gsd_ew, anchors)

            for off in range(n_board):
                i = proc_order[b_s + off]
                idx_ns = ns_idx[i]
                idx_ew = ew_idx[i]
                r_ns_self = np.float64(buf_ns[off])
                r_ew_self = np.float64(buf_ew[off])
                if n_board >= 2:
                    field_avg_ns = (sum_ns - r_ns_self) / (n_board - 1)
                    field_avg_ew = (sum_ew - r_ew_self) / (n_board - 1)
                else:
                    field_avg_ns = r_ns_self
                    field_avg_ew = r_ew_self
                e_ns = 1.0 / (1.0 + 10.0 ** (-(r_ns_self - field_avg_ns) / elo_scale))
                e_ew = 1.0 / (1.0 + 10.0 ** (-(r_ew_self - field_avg_ew) / elo_scale))
                boost_ns = 1.5 if bp_ns[idx_ns] < provisional_boost_until else 1.0
                boost_ew = 1.5 if bp_ew[idx_ew] < provisional_boost_until else 1.0
                sc = np.float64(scale[i])
                em = np.float64(emp[i])
                k_ns = k_base * boost_ns * sc * st_ns * fs_ns * em
                k_ew = k_base * boost_ew * sc * st_ew * fs_ew * em

                r_ns_before[i] = buf_ns[off]
                r_ew_before[i] = buf_ew[off]
                e_ns_out[i] = e_ns
                e_ew_out[i] = e_ew
                sd_ns_out[i] = sd_ns
                sd_ew_out[i] = sd_ew
                mean_ns_out[i] = mean_ns
                mean_ew_out[i] = mean_ew

                s_ns = _elo_score(pct, i, skip_nan, score_amplifier)
                if s_ns == -1.0:
                    continue
                s_ew = 1.0 - s_ns
                delta_ns[idx_ns] += k_ns * (s_ns - e_ns)
                delta_ew[idx_ew] += k_ew * (s_ew - e_ew)
                bc_ns[idx_ns] += 1
                bc_ew[idx_ew] += 1
            b_s = b_e

        code = sess_codes[s]
        _elo_commit(part_ns, np_ns, ratings_ns, delta_ns, bc_ns, bp_ns, ns_sessions,
                    seen_ns, use_seen, code, n_codes, null_ns, initial_rating, min_rating, max_rating)
        _elo_commit(part_ew, np_ew, ratings_ew, delta_ew, bc_ew, bp_ew, ew_sessions,
                    seen_ew, use_seen, code, n_codes, null_ew, initial_rating, min_rating, max_rating)

        for q in range(s_start, s_end):
            i = proc_order[q]
            r_ns_after[i] = ratings_ns[ns_idx[i]]
            r_ew_after[i] = ratings_ew[ew_idx[i]]
            n_ns_out[i] = ns_sessions[ns_idx[i]]
            n_ew_out[i] = ew_sessions[ew_idx[i]]
            delta_before[i] = r_ns_before[i] - r_ew_before[i]
            delta_after[i] = r_ns_after[i] - r_ew_after[i]


def _elo_player_k(boards, k_base, boost, provisional_boost_until, k_decay_n0, k_floor):
    """A player's K before the per-board scales. k_decay_n0 <= 0: k_base, x boost while boards <
    provisional_boost_until (the step). k_decay_n0 > 0: max(k_floor, k_base x boost / sqrt(1 + boards / k_decay_n0)),
    a K that starts at k_base x boost and falls with boards played (elo-parity-study, 2026-12-17)."""
    if k_decay_n0 > 0.0:
        return max(k_floor, k_base * boost / np.sqrt(1.0 + boards / k_decay_n0))
    return k_base * (boost if boards < provisional_boost_until else 1.0)


def _elo_player_kernel(
    proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes,
    board, idx_n, idx_s, idx_e, idx_w, pct, skip_nan, scale, emp,
    n_ns, n_ew, null_ns, null_ew, max_len,
    initial_rating, k_base, provisional_boost_until, elo_scale, score_amplifier,
    min_rating, max_rating, gsd_ns, gsd_ew, anchors,
    boost, merged, start_ns, start_ew, k_decay_n0, k_floor,
    r_n_before, r_s_before, r_e_before, r_w_before, e_ns_out, e_ew_out,
    r_n_after, r_s_after, r_e_after, r_w_after,
    n_n_out, n_s_out, n_e_out, n_w_out,
    sd_ns_out, sd_ew_out, mean_ns_out, mean_ew_out,
):
    # ``merged``: one rating per player in both directions. The N/S and E/W
    # index maps are then one map, and the E/W state arrays are the N/S ones
    # (a player committed once per session, whichever direction marked them
    # first; Howell players who switch direction share one delta).
    # ``start_ns`` / ``start_ew``: each slot's starting rating.
    ratings_ns = start_ns.copy()
    bp_ns = np.zeros(n_ns, dtype=np.int32)
    ns_sessions = np.zeros(n_ns, dtype=np.int32)
    delta_ns = np.zeros(n_ns, dtype=np.float64)
    bc_ns = np.zeros(n_ns, dtype=np.int32)
    mark_ns = np.full(n_ns, -1, dtype=np.int64)
    seen_ns = {np.int64(-1)}
    if merged:
        ratings_ew = ratings_ns
        bp_ew = bp_ns
        ew_sessions = ns_sessions
        delta_ew = delta_ns
        bc_ew = bc_ns
        mark_ew = mark_ns
        seen_ew = seen_ns
    else:
        ratings_ew = start_ew.copy()
        bp_ew = np.zeros(n_ew, dtype=np.int32)
        ew_sessions = np.zeros(n_ew, dtype=np.int32)
        delta_ew = np.zeros(n_ew, dtype=np.float64)
        bc_ew = np.zeros(n_ew, dtype=np.int32)
        mark_ew = np.full(n_ew, -1, dtype=np.int64)
        seen_ew = {np.int64(-1)}
    part_ns = np.zeros(n_ns, dtype=np.int64)
    part_ew = np.zeros(n_ew, dtype=np.int64)
    buf_ns = np.zeros(max_len, dtype=np.float32)
    buf_ew = np.zeros(max_len, dtype=np.float32)
    tmp = np.zeros(max_len, dtype=np.float32)
    two = np.float32(2.0)

    for s in range(sess_starts.shape[0]):
        s_start = sess_starts[s]
        s_end = sess_ends[s]
        np_ns = 0
        np_ew = 0
        for q in range(s_start, s_end):
            i = proc_order[q]
            np_ns = _elo_mark(idx_n[i], s, mark_ns, part_ns, np_ns, delta_ns, bc_ns)
            np_ns = _elo_mark(idx_s[i], s, mark_ns, part_ns, np_ns, delta_ns, bc_ns)
            np_ew = _elo_mark(idx_e[i], s, mark_ew, part_ew, np_ew, delta_ew, bc_ew)
            np_ew = _elo_mark(idx_w[i], s, mark_ew, part_ew, np_ew, delta_ew, bc_ew)

        b_s = s_start
        while b_s < s_end:
            b_e = b_s + 1
            while b_e < s_end and board[proc_order[b_e]] == board[proc_order[b_e - 1]]:
                b_e += 1
            n_board = b_e - b_s
            # Partnership rating = float32 mean of the two seats' snapshots.
            for off in range(n_board):
                i = proc_order[b_s + off]
                buf_ns[off] = (ratings_ns[idx_n[i]] + ratings_ns[idx_s[i]]) / two
                buf_ew[off] = (ratings_ew[idx_e[i]] + ratings_ew[idx_w[i]]) / two
            sum_ns, mean_ns, sd_ns, st_ns, fs_ns = _elo_board_field(buf_ns, n_board, tmp, initial_rating, gsd_ns, anchors)
            sum_ew, mean_ew, sd_ew, st_ew, fs_ew = _elo_board_field(buf_ew, n_board, tmp, initial_rating, gsd_ew, anchors)

            for off in range(n_board):
                i = proc_order[b_s + off]
                pn = idx_n[i]
                ps = idx_s[i]
                pe = idx_e[i]
                pw = idx_w[i]
                ns_self = np.float64(buf_ns[off])
                ew_self = np.float64(buf_ew[off])
                if n_board >= 2:
                    field_avg_ns = (sum_ns - ns_self) / (n_board - 1)
                    field_avg_ew = (sum_ew - ew_self) / (n_board - 1)
                else:
                    field_avg_ns = ns_self
                    field_avg_ew = ew_self
                e_ns = 1.0 / (1.0 + 10.0 ** (-(ns_self - field_avg_ns) / elo_scale))
                e_ew = 1.0 / (1.0 + 10.0 ** (-(ew_self - field_avg_ew) / elo_scale))
                sc = np.float64(scale[i])
                em = np.float64(emp[i])
                k_n = _elo_player_k(bp_ns[pn], k_base, boost, provisional_boost_until, k_decay_n0, k_floor) * sc * st_ns * fs_ns * em
                k_s = _elo_player_k(bp_ns[ps], k_base, boost, provisional_boost_until, k_decay_n0, k_floor) * sc * st_ns * fs_ns * em
                k_e = _elo_player_k(bp_ew[pe], k_base, boost, provisional_boost_until, k_decay_n0, k_floor) * sc * st_ew * fs_ew * em
                k_w = _elo_player_k(bp_ew[pw], k_base, boost, provisional_boost_until, k_decay_n0, k_floor) * sc * st_ew * fs_ew * em

                r_n_before[i] = ratings_ns[pn]
                r_s_before[i] = ratings_ns[ps]
                r_e_before[i] = ratings_ew[pe]
                r_w_before[i] = ratings_ew[pw]
                e_ns_out[i] = e_ns
                e_ew_out[i] = e_ew
                sd_ns_out[i] = sd_ns
                sd_ew_out[i] = sd_ew
                mean_ns_out[i] = mean_ns
                mean_ew_out[i] = mean_ew

                s_ns = _elo_score(pct, i, skip_nan, score_amplifier)
                if s_ns == -1.0:
                    continue
                res_ns = s_ns - e_ns
                res_ew = (1.0 - s_ns) - e_ew
                # Split the partnership delta 50/50 across the two seats.
                delta_ns[pn] += 0.5 * k_n * res_ns
                delta_ns[ps] += 0.5 * k_s * res_ns
                delta_ew[pe] += 0.5 * k_e * res_ew
                delta_ew[pw] += 0.5 * k_w * res_ew
                bc_ns[pn] += 1
                bc_ns[ps] += 1
                bc_ew[pe] += 1
                bc_ew[pw] += 1
            b_s = b_e

        code = sess_codes[s]
        _elo_commit(part_ns, np_ns, ratings_ns, delta_ns, bc_ns, bp_ns, ns_sessions,
                    seen_ns, use_seen, code, n_codes, null_ns, initial_rating, min_rating, max_rating)
        _elo_commit(part_ew, np_ew, ratings_ew, delta_ew, bc_ew, bp_ew, ew_sessions,
                    seen_ew, use_seen, code, n_codes, null_ew, initial_rating, min_rating, max_rating)

        for q in range(s_start, s_end):
            i = proc_order[q]
            r_n_after[i] = ratings_ns[idx_n[i]]
            r_s_after[i] = ratings_ns[idx_s[i]]
            r_e_after[i] = ratings_ew[idx_e[i]]
            r_w_after[i] = ratings_ew[idx_w[i]]
            n_n_out[i] = ns_sessions[idx_n[i]]
            n_s_out[i] = ns_sessions[idx_s[i]]
            n_e_out[i] = ew_sessions[idx_e[i]]
            n_w_out[i] = ew_sessions[idx_w[i]]


_ELO_JIT_NAMES = (
    "_elo_block_sum_f32",
    "_elo_pairwise_sum_f32",
    "_elo_stratum_scale_k",
    "_elo_field_strength_scale_k",
    "_elo_board_field",
    "_elo_score",
    "_elo_mark",
    "_elo_commit",
    "_elo_pair_kernel",
    "_elo_player_k",
    "_elo_player_kernel",
)
_ELO_JIT_DONE = False
_ELO_JIT_LOCK = threading.Lock()


def _elo_ensure_jit() -> bool:
    """Compile the Elo kernels with numba once; False if numba is missing."""
    global _ELO_JIT_DONE
    with _ELO_JIT_LOCK:
        if not _ELO_JIT_DONE:
            try:
                import numba
            except ImportError:
                logger.warning("numba not installed; Elo kernels run as plain Python (slow).")
                _ELO_JIT_DONE = True
                return False
            g = globals()
            # Callees first; numba binds globals when a kernel compiles.
            for name in _ELO_JIT_NAMES:
                g[name] = numba.njit(cache=True, nogil=True)(g[name])
            _ELO_JIT_DONE = True
    return not isinstance(globals()["_elo_pair_kernel"], type(_elo_ensure_jit))


def _elo_dense_ids(cols: List[pl.Series]) -> Tuple[List[np.ndarray], int, int]:
    """Map id columns to shared dense int64 indexes.

    Returns (index arrays, slot count, null slot or -1). Nulls share one slot,
    like the None key of the old dicts.
    """
    allv = pl.concat([c.rename("v") for c in cols])
    # Sorted, so codes follow the id sort order (session ids rely on that).
    uniq = allv.drop_nulls().unique().sort()
    n_uniq = uniq.len()
    has_null = allv.null_count() > 0
    lut = pl.DataFrame({"v": uniq, "k": pl.int_range(0, n_uniq, eager=True, dtype=pl.Int64)})
    out = []
    for c in cols:
        # Hash join is much faster than search_sorted on strings. Null ids
        # find no match and go to the null slot.
        codes = (
            pl.DataFrame({"v": c.rename("v")})
            .join(lut, on="v", how="left", maintain_order="left")
            .get_column("k")
            .fill_null(n_uniq)
        )
        out.append(codes.to_numpy())
    return out, n_uniq + (1 if has_null else 0), (n_uniq if has_null else -1)


def _elo_session_layout(df_sorted: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, np.ndarray]:
    """Processing order and session runs, as in the old loops.

    Rows are lexsorted by (Date, session_id, Board); a session is a run of
    equal session_id in that order. String session ids are replaced by codes
    with the same sort order, which keeps the (stable) lexsort identical.
    Returns proc_order, run starts, run ends, per-run session code, whether a
    session id spans several runs, the code count, and the Board array.
    """
    n_rows = df_sorted.height
    sid = df_sorted["session_id"]
    if sid.dtype.is_numeric() or sid.dtype.is_temporal():
        session_ids = sid.to_numpy()
    else:
        (codes,), _, _ = _elo_dense_ids([sid])
        session_ids = codes
    if "Date" in df_sorted.columns:
        date_arr = df_sorted["Date"].to_numpy()
    else:
        date_arr = np.zeros(n_rows, dtype=np.int64)
    if "Board" in df_sorted.columns:
        board_arr = df_sorted["Board"].to_numpy()
    else:
        board_arr = np.zeros(n_rows, dtype=np.int32)
    proc_order = np.lexsort((board_arr, session_ids, date_arr)).astype(np.int64)

    sess_proc_seq = session_ids[proc_order]
    if n_rows > 0:
        sess_change = np.where(sess_proc_seq[:-1] != sess_proc_seq[1:])[0] + 1
        starts = np.concatenate(([0], sess_change)).astype(np.int64)
        ends = np.concatenate((sess_change, [n_rows])).astype(np.int64)
    else:
        starts = np.array([], dtype=np.int64)
        ends = np.array([], dtype=np.int64)

    # Old code kept a set of session ids per entity. Only needed when one
    # session id shows up in more than one run (e.g. split across dates).
    run_vals = sess_proc_seq[starts]
    uniq_vals, run_codes = np.unique(run_vals, return_inverse=True)
    use_seen = len(uniq_vals) != len(run_vals)
    # Board compared as float64 so NaN boards never match (as in numpy !=).
    board_f = board_arr.astype(np.float64)
    return proc_order, starts, ends, run_codes.astype(np.int64), bool(use_seen), int(len(uniq_vals)), board_f


def _elo_pct_array(df_sorted: pl.DataFrame) -> Tuple[np.ndarray, bool]:
    """Pct_NS as numpy plus whether NaN rows are skipped (always, since 2026-10-24).

    The old loop skipped NaN only for float64 values (isinstance(x, float)).
    Pct_NS is float32, so one NaN (or null, which becomes NaN here) reached
    the update and made every later rating of those players NaN. NaN rows are
    now skipped like out-of-range ones. Current data has none, so outputs
    are unchanged.
    """
    pct = df_sorted["Pct_NS"].to_numpy()
    if pct.dtype.kind != "f":
        pct = pct.astype(np.float64)
    return pct, True


def _elo_section_scale(df_sorted: pl.DataFrame, n_rows: int, max_section_pairs: float) -> np.ndarray:
    """Section-size K scale sqrt((pairs-1)/11), pairs capped at max_section_pairs."""
    scale = np.ones(n_rows, dtype=np.float32)
    if "Section_Pairs" in df_sorted.columns:
        pairs = df_sorted["Section_Pairs"].cast(pl.Float32).to_numpy()
    elif "Num_Pairs" in df_sorted.columns:
        pairs = df_sorted["Num_Pairs"].cast(pl.Float32).to_numpy()
    elif "MP_Top" in df_sorted.columns:
        pairs = (df_sorted["MP_Top"].cast(pl.Float32).to_numpy() / 2.0) + 1.0
    else:
        pairs = None
    if pairs is not None:
        # Sanitize: NaN/inf -> 1.0 (no scale boost). Then cap to max_section_pairs
        # so a junk upstream value can't drive K to absurd multiples (the original
        # bug behind ±100k Elo outliers — see TODO.md).
        pairs = np.where(np.isfinite(pairs), pairs, 1.0)
        pairs = np.minimum(pairs, np.float32(max_section_pairs))
        with np.errstate(invalid="ignore"):
            valid = pairs > 1.0
        scale_valid = np.sqrt(np.maximum(pairs[valid] - 1.0, 1.0) / 11.0)
        scale[valid] = scale_valid
    return scale


def _elo_anchors() -> np.ndarray:
    return np.array([
        STRATUM_DAMPENING_LOW_RATIO, STRATUM_DAMPENING_HIGH_RATIO, STRATUM_DAMPENING_K_MIN,
        FIELD_STRENGTH_Z_FULL, FIELD_STRENGTH_Z_FLOOR, FIELD_STRENGTH_K_MIN,
    ], dtype=np.float64)


def _elo_attach(df_sorted: pl.DataFrame, out_df: pl.DataFrame, replace_existing: bool) -> pl.DataFrame:
    if replace_existing:
        cols = [c for c in out_df.columns if c in df_sorted.columns]
        if cols:
            df_sorted = df_sorted.drop(cols)
    return df_sorted.hstack(out_df)


def compute_pair_matchpoint_elo_ratings(
    df_sorted: pl.DataFrame,
    *,
    initial_rating: float = 1500.0,
    k_base: float = 24.0,
    provisional_boost_until: int = 100,  # boards per pair-direction
    minimum_sessions: int = 10,  # minimum sessions required for non-None rating
    elo_scale: float = 400.0,
    score_amplifier: float = 1.0,
    replace_existing: bool = True,
    max_section_pairs: float = 60.0,   # cap Section_Pairs before scale = sqrt((p-1)/11)
    min_rating: float = 200.0,         # hard floor for the running rating
    max_rating: float = 3000.0,        # hard ceiling for the running rating
    global_stdev_ns: float | None = None,  # K-dampening normalizer; auto-derived if None
    global_stdev_ew: float | None = None,
) -> pl.DataFrame:
    """Compute field-relative Elo-style ratings for pairs on matchpoint events.

    Purpose:
    - Calculate Elo-style skill ratings for bridge pairs based on matchpoint
      performance.
    - **Field-relative expectation:** because Pct_NS is the matchpoint
      percentage of the NS pair against the WHOLE NS field on that board (not
      a head-to-head match against the EW pair at their own table), the
      expected score is computed against the same-direction field average,
      not against the opposing pair's rating. The previous head-to-head
      formulation systematically inflated weak pairs and deflated strong
      pairs whenever they faced opponents from a different stratum — the
      structural source of the "intermediate strata appearing in the top Elo
      rankings" problem.
    - **Per-session snapshot:** within a single session every board uses the
      pair's rating as it stood at session start. Boards within a session are
      simultaneous events under MP scoring, so they all see the same field.
      Updates accumulate across the session's boards and commit at session
      end. This eliminates the within-session ordering artifacts of the
      previous per-row update.
    - **K-dampening on stratum-mixed fields:** when a board's same-direction
      field-Elo stdev (relative to the global stdev) exceeds the typical
      level, the K-factor is reduced linearly (full K up to ratio
      ``STRATUM_DAMPENING_LOW_RATIO``, down to ``STRATUM_DAMPENING_K_MIN`` by
      ``STRATUM_DAMPENING_HIGH_RATIO``). Anchors come from
      ``src/acbl/acbl_analyze_field_stdev.py``.
    - **K-dampening on weak fields (the "Zubatch fix"):** when a board's
      same-direction field MEAN is below the population mean
      (``initial_rating``), the K-factor is additionally reduced via
      :func:`_field_strength_scale`. Without this, a player who wins
      consistently in a 3-table novice club accumulates Elo at the same
      rate as a player winning in a regional Open pair event — pure-Elo
      math has no way to distinguish those two situations because both
      score above their own (very different-strength) fields. With this
      term, weak-field gains are damped from full K at z=0 down to
      ``FIELD_STRENGTH_K_MIN`` at z=``FIELD_STRENGTH_Z_FLOOR``.
    - **K-scale on event MP-limit (ACBL strata):** when column
      ``strata_bucket`` is present (from ``acbl_elo_ratings_create.py``),
      Open/unlimited events use full K while restricted flights
      (0-299, NLM/0-500, …) use sharply reduced K via
      :func:`_event_mp_limit_k_scale` / ``EVENT_MP_LIMIT_K_SCALE``. Open
      results therefore dominate rating movement.
    - Preserves the previous safety net: provisional boost for new pairs,
      hard rating clamp, Section_Pairs scaling, leakage-safe Before values.

    Parameters:
    - df_sorted: DataFrame whose rows are board×table results. Must be in a
      chronologically meaningful order at the session granularity (sessions
      processed oldest first). Boards within each session are re-grouped
      internally via a (Date, session_id, Board) lexsort, so the input
      ordering only needs to be correct at session level.
    - initial_rating: starting rating for all entities.
    - k_base: base K-factor.
    - provisional_boost_until: boards threshold for larger early K.
    - minimum_sessions: minimum sessions required for non-None rating (default 10).
    - elo_scale: denominator in logistic expectation (chess default 400.0).
    - score_amplifier: amplifies per-board score around 0.5 (1.0 = no change).
    - replace_existing: if True, drop existing output columns before adding new ones.
    - max_section_pairs: hard cap applied to `Section_Pairs`/`Num_Pairs`/`MP_Top`
      before computing the K-factor scale `sqrt((pairs-1)/11)`. Bad upstream
      values (e.g. a junk MP_Top) used to push the scale to absurd multiples
      and blow ratings into ±100k territory. Default 60 -> max scale ≈ 2.32.
    - min_rating / max_rating: hard clamp band for the running rating. Belt-and-
      suspenders guard so a single pathological row can't poison every future
      board for that pair. See TODO.md "K-factor / Elo outlier blow-up".

    Input columns:
    - `Pct_NS`, `session_id` (required).
    - `Player_ID_<N|S|E|W>` (preferred; used to derive stable pair IDs) OR
      `Pair_Number_<NS|EW>` (fallback, session-scoped, INCORRECT across sessions).
    - `Date`, `Board` (optional but recommended): used for the
      (Date, session_id, Board) processing sort. If absent, falls back to
      input order with a single-row-per-board interpretation.
    - `Section_Pairs` / `Num_Pairs` / `MP_Top` (optional, K-factor scale).
    - `Elo_R_NS_Before` / `Elo_R_EW_Before` from a previous run (optional):
      used as a global-stdev seed for the K-dampening ratio.

    Output columns:
    - `Elo_R_NS_Before`, `Elo_R_EW_Before`: Per-table snapshot rating used as
      input for the board's update (pl.Float32, None if Elo_N < minimum_sessions).
      Equals the pair's rating at the start of this session.
    - `Elo_E_NS`, `Elo_E_EW`: Field-relative expected scores (pl.Float32).
      **Semantic change:** these are no longer head-to-head match win
      probabilities; each side's expected score is the probability of beating
      the same-direction self-excluded field average. `Elo_E_NS + Elo_E_EW` is
      generally != 1.
    - `Elo_R_NS`, `Elo_R_EW`: Updated ratings after this session's boards
      have all been committed (pl.Float32, None if Elo_N < minimum_sessions).
    - `Elo_N_NS`, `Elo_N_EW`: Number of unique sessions played by each pair.
    - `Elo_Delta_Before`, `Elo_Delta_After`: Rating differentials NS minus EW
      at the start and end of this session.
    - `Field_Stdev_NS`, `Field_Stdev_EW`: Same-direction Elo stdev across
      pairs that played this board (pl.Float32). Useful for drill-downs and
      sanity checks on how stratum-mixed the field was.

    Returns:
    - Original DataFrame with the listed columns appended.
    """
    out_df = _pair_elo_frame(
        df_sorted,
        initial_rating=initial_rating,
        k_base=k_base,
        provisional_boost_until=provisional_boost_until,
        minimum_sessions=minimum_sessions,
        elo_scale=elo_scale,
        score_amplifier=score_amplifier,
        max_section_pairs=max_section_pairs,
        min_rating=min_rating,
        max_rating=max_rating,
        global_stdev_ns=global_stdev_ns,
        global_stdev_ew=global_stdev_ew,
    )
    return _elo_attach(df_sorted, out_df, replace_existing)


def _pair_elo_frame(
    df_sorted: pl.DataFrame,
    *,
    initial_rating: float = 1500.0,
    k_base: float = 24.0,
    provisional_boost_until: int = 100,
    minimum_sessions: int = 10,
    elo_scale: float = 400.0,
    score_amplifier: float = 1.0,
    max_section_pairs: float = 60.0,
    min_rating: float = 200.0,
    max_rating: float = 3000.0,
    global_stdev_ns: float | None = None,
    global_stdev_ew: float | None = None,
) -> pl.DataFrame:
    """Output columns of compute_pair_matchpoint_elo_ratings (not attached)."""
    need_cols = {"Pct_NS", "session_id"}
    missing = need_cols - set(df_sorted.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    has_player_ids = all(
        c in df_sorted.columns
        for c in ("Player_ID_N", "Player_ID_S", "Player_ID_E", "Player_ID_W")
    )
    if has_player_ids:
        df_sorted = df_sorted.with_columns(
            _Pair_ID_NS=pair_key_expr("Player_ID_N", "Player_ID_S"),
            _Pair_ID_EW=pair_key_expr("Player_ID_E", "Player_ID_W"),
        )
        ns_pair_col, ew_pair_col = "_Pair_ID_NS", "_Pair_ID_EW"
    else:
        if not {"Pair_Number_NS", "Pair_Number_EW"}.issubset(df_sorted.columns):
            raise ValueError(
                "compute_pair_matchpoint_elo_ratings: need either "
                "Player_ID_<N|S|E|W> (preferred) or Pair_Number_NS/EW (fallback)."
            )
        import warnings
        warnings.warn(
            "compute_pair_matchpoint_elo_ratings: Player_ID_<seat> columns "
            "not found. Falling back to session-scoped Pair_Number_NS/EW — "
            "this conflates unrelated partnerships across sessions and is "
            "INCORRECT. See TODO.md 'Pair-level Elo column is broken'.",
            stacklevel=3,
        )
        ns_pair_col, ew_pair_col = "Pair_Number_NS", "Pair_Number_EW"

    n_rows = df_sorted.height
    pct_ns, skip_nan = _elo_pct_array(df_sorted)
    scale = _elo_section_scale(df_sorted, n_rows, max_section_pairs)

    # Dense pair indexes per direction (stable Player_ID key when available,
    # session-scoped Pair_Number otherwise). Null ids share one slot.
    (ns_indices,), n_ns_slots, null_ns = _elo_dense_ids([df_sorted[ns_pair_col]])
    (ew_indices,), n_ew_slots, null_ew = _elo_dense_ids([df_sorted[ew_pair_col]])

    # Outputs (indexed by ORIGINAL row position)
    r_ns_before_arr = np.empty(n_rows, dtype=np.float32)
    r_ew_before_arr = np.empty(n_rows, dtype=np.float32)
    e_ns_arr = np.empty(n_rows, dtype=np.float32)
    e_ew_arr = np.empty(n_rows, dtype=np.float32)
    r_ns_after_arr = np.empty(n_rows, dtype=np.float32)
    r_ew_after_arr = np.empty(n_rows, dtype=np.float32)
    n_ns_arr = np.empty(n_rows, dtype=np.int32)
    n_ew_arr = np.empty(n_rows, dtype=np.int32)
    delta_before_arr = np.empty(n_rows, dtype=np.float32)
    delta_after_arr = np.empty(n_rows, dtype=np.float32)
    field_stdev_ns_arr = np.empty(n_rows, dtype=np.float32)
    field_stdev_ew_arr = np.empty(n_rows, dtype=np.float32)
    # Per-board same-direction field MEAN. Output as a diagnostic column so
    # the API/Streamlit can show how strong each board's field was, and so
    # downstream analyses can verify the new field-strength dampening.
    field_mean_ns_arr = np.empty(n_rows, dtype=np.float32)
    field_mean_ew_arr = np.empty(n_rows, dtype=np.float32)

    # K-dampening seeds. Order of preference:
    #   1. Caller-supplied global_stdev_ns / _ew (e.g., from a previous-run
    #      acbl_<side>_elo_ratings.parquet read by acbl_elo_ratings_create.py).
    #   2. Stdev of an existing Before column in df_sorted (rarely populated;
    #      the input augmented parquet doesn't carry Elo cols).
    #   3. STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV.
    if global_stdev_ns is None:
        global_stdev_ns = _global_stdev_seed(df_sorted, "Elo_R_NS_Before")
    if global_stdev_ew is None:
        global_stdev_ew = _global_stdev_seed(df_sorted, "Elo_R_EW_Before")
    event_mp_scale = _event_mp_limit_scale_array(df_sorted, n_rows)
    logger.info(
        "compute_pair_matchpoint_elo_ratings: K-dampening seeds "
        f"global_stdev_ns={global_stdev_ns:.2f} global_stdev_ew={global_stdev_ew:.2f}; "
        f"stratum anchors low={STRATUM_DAMPENING_LOW_RATIO} high={STRATUM_DAMPENING_HIGH_RATIO} "
        f"k_min={STRATUM_DAMPENING_K_MIN}; "
        f"field-strength anchors z_full={FIELD_STRENGTH_Z_FULL} z_floor={FIELD_STRENGTH_Z_FLOOR} "
        f"k_min={FIELD_STRENGTH_K_MIN} pop_mean={initial_rating}; "
        f"event_mp_limit_scale={'strata_bucket' if 'strata_bucket' in df_sorted.columns else 'absent→1.0'} "
        f"map={EVENT_MP_LIMIT_K_SCALE}"
    )

    # Processing order: (Date, session_id, Board) so a session's boards are
    # contiguous and oldest sessions are processed first. Falls back gracefully
    # when Date / Board are absent.
    proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes, board_f = _elo_session_layout(df_sorted)
    max_len = int((sess_ends - sess_starts).max()) if sess_starts.size else 0

    # Per-session loop with per-board field-relative updates and per-session
    # commit, compiled with numba (see _elo_pair_kernel).
    _elo_ensure_jit()
    _elo_pair_kernel(
        proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes,
        board_f, ns_indices, ew_indices, pct_ns, skip_nan, scale, event_mp_scale,
        n_ns_slots, n_ew_slots, null_ns, null_ew, max_len,
        float(initial_rating), float(k_base), int(provisional_boost_until), float(elo_scale),
        float(score_amplifier), float(min_rating), float(max_rating),
        float(global_stdev_ns), float(global_stdev_ew), _elo_anchors(),
        r_ns_before_arr, r_ew_before_arr, e_ns_arr, e_ew_arr, r_ns_after_arr, r_ew_after_arr,
        n_ns_arr, n_ew_arr, delta_before_arr, delta_after_arr,
        field_stdev_ns_arr, field_stdev_ew_arr, field_mean_ns_arr, field_mean_ew_arr,
    )

    # Set Elo ratings to None if session count is less than minimum_sessions
    r_ns_final = np.where(n_ns_arr < minimum_sessions, np.nan, r_ns_after_arr)
    r_ew_final = np.where(n_ew_arr < minimum_sessions, np.nan, r_ew_after_arr)
    r_ns_before_final = np.where(n_ns_arr < minimum_sessions, np.nan, r_ns_before_arr)
    r_ew_before_final = np.where(n_ew_arr < minimum_sessions, np.nan, r_ew_before_arr)

    out_df = pl.DataFrame({
        "Elo_R_NS_Before": r_ns_before_final,
        "Elo_R_EW_Before": r_ew_before_final,
        "Elo_E_NS": e_ns_arr,
        "Elo_E_EW": e_ew_arr,
        "Elo_R_NS": r_ns_final,
        "Elo_R_EW": r_ew_final,
        "Elo_N_NS": n_ns_arr,
        "Elo_N_EW": n_ew_arr,
        "Elo_Delta_Before": delta_before_arr,
        "Elo_Delta_After": delta_after_arr,
        "Field_Stdev_NS": field_stdev_ns_arr,
        "Field_Stdev_EW": field_stdev_ew_arr,
        "Field_Mean_NS": field_mean_ns_arr,
        "Field_Mean_EW": field_mean_ew_arr,
    })
    return out_df


def compute_player_matchpoint_elo_ratings(
    df_sorted: pl.DataFrame,
    *,
    initial_rating: float = 1500.0,
    k_base: float = 24.0,
    provisional_boost_until: int = 100,  # boards per player-direction
    minimum_sessions: int = 10,  # minimum sessions required for non-None rating
    elo_scale: float = 400.0,
    score_amplifier: float = 1.0,
    replace_existing: bool = True,
    max_section_pairs: float = 60.0,   # cap Section_Pairs before scale = sqrt((p-1)/11)
    min_rating: float = 200.0,         # hard floor for the running rating
    max_rating: float = 3000.0,        # hard ceiling for the running rating
    global_stdev_ns: float | None = None,  # K-dampening normalizer; auto-derived if None
    global_stdev_ew: float | None = None,
    boost: float = 1.5,                # K multiplier for the first provisional_boost_until boards
    merged: bool = False,              # one rating per player for both directions
    start_rating_cols: tuple[str, str, str, str] | None = None,  # per-seat starting ratings
    k_decay_n0: float = 0.0,           # > 0: K falls with boards played (see _elo_player_k)
    k_floor: float = 0.0,              # the falling K's floor
) -> pl.DataFrame:
    """Compute field-relative Elo-style player ratings for duplicate boards.

    Purpose:
    - Mirrors :func:`compute_pair_matchpoint_elo_ratings` but at the
      individual-player granularity. Partnership rating is taken as the mean
      of the two players' running ratings; updates split 50/50 across the
      partnership.
    - Uses the same field-relative expectation, per-session snapshot/commit,
      and stratum-mixed K-dampening described in the pair function.
    - The "field" for an NS partnership at a board is the set of partnership
      averages of all NS partnerships that played that board; self is
      excluded when computing the expected score.

    Parameters:
    - df_sorted: DataFrame whose rows are board×table results, ordered such
      that sessions appear oldest first. Boards within each session are
      re-grouped internally via a (Date, session_id, Board) lexsort.
    - initial_rating, k_base, provisional_boost_until, minimum_sessions,
      elo_scale, score_amplifier, max_section_pairs, min_rating, max_rating:
      same semantics as :func:`compute_pair_matchpoint_elo_ratings`.

    Input columns:
    - `Player_ID_N`, `Player_ID_S`, `Player_ID_E`, `Player_ID_W`, `Pct_NS`,
      `session_id` (required).
    - `Date`, `Board` (optional but recommended for processing-order sort).
    - `Section_Pairs` / `Num_Pairs` / `MP_Top` (optional, K-factor scale).
    - `Elo_R_N_Before` (optional, used as global-stdev seed for K-dampening
      ratio; falls back to ``STRATUM_DAMPENING_FALLBACK_GLOBAL_STDEV``).

    Output columns:
    - `Elo_R_{N|S|E|W}_Before`: session-start snapshot per seat (pl.Float32).
    - `Elo_E_NS`, `Elo_E_EW`: field-relative expected scores for each
      partnership (pl.Float32). **Semantic change** from previous releases:
      these no longer sum to 1 — each is the expected score against the
      same-direction self-excluded field average.
    - `Elo_R_{N|S|E|W}`: post-session-commit ratings (pl.Float32).
    - `Elo_N_{N|S|E|W}`: number of unique sessions played (pl.Int32).
    - `Field_Stdev_NS_Player`, `Field_Stdev_EW_Player`: same-direction stdev
      of the partnership-rating field at this board (pl.Float32). Different
      column name from the pair function so both sets can coexist when the
      same dataframe carries both pair- and player-Elo columns.

    Returns:
    - Original DataFrame with the listed columns appended.
    """
    out_df = _player_elo_frame(
        df_sorted,
        initial_rating=initial_rating,
        k_base=k_base,
        provisional_boost_until=provisional_boost_until,
        minimum_sessions=minimum_sessions,
        elo_scale=elo_scale,
        score_amplifier=score_amplifier,
        max_section_pairs=max_section_pairs,
        min_rating=min_rating,
        max_rating=max_rating,
        global_stdev_ns=global_stdev_ns,
        global_stdev_ew=global_stdev_ew,
        boost=boost,
        merged=merged,
        start_rating_cols=start_rating_cols,
        k_decay_n0=k_decay_n0,
        k_floor=k_floor,
    )
    return _elo_attach(df_sorted, out_df, replace_existing)


def _player_elo_frame(
    df_sorted: pl.DataFrame,
    *,
    initial_rating: float = 1500.0,
    k_base: float = 24.0,
    provisional_boost_until: int = 100,
    minimum_sessions: int = 10,
    elo_scale: float = 400.0,
    score_amplifier: float = 1.0,
    max_section_pairs: float = 60.0,
    min_rating: float = 200.0,
    max_rating: float = 3000.0,
    global_stdev_ns: float | None = None,
    global_stdev_ew: float | None = None,
    boost: float = 1.5,
    merged: bool = False,
    start_rating_cols: tuple[str, str, str, str] | None = None,
    k_decay_n0: float = 0.0,
    k_floor: float = 0.0,
) -> pl.DataFrame:
    """Output columns of compute_player_matchpoint_elo_ratings (not attached).

    ``boost``: K multiplier while a player has fewer than
    ``provisional_boost_until`` boards. ``merged``: one rating per player for
    both directions instead of separate N/S and E/W ratings.
    ``start_rating_cols``: per-seat columns (N, S, E, W) holding the rating a
    player starts from; each player takes the first non-null value in
    processing order, and players with none start at ``initial_rating``.
    """
    need_cols = {
        "Player_ID_N",
        "Player_ID_S",
        "Player_ID_E",
        "Player_ID_W",
        "Pct_NS",
        "session_id",
    }
    missing = need_cols - set(df_sorted.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    n_rows = df_sorted.height
    pct_ns, skip_nan = _elo_pct_array(df_sorted)
    scale = _elo_section_scale(df_sorted, n_rows, max_section_pairs)

    if merged:
        # One map for all four seats: a player's rating follows them across directions.
        (idx_n_arr, idx_s_arr, idx_e_arr, idx_w_arr), n_ns_slots, null_ns = _elo_dense_ids(
            [df_sorted["Player_ID_N"], df_sorted["Player_ID_S"], df_sorted["Player_ID_E"], df_sorted["Player_ID_W"]]
        )
        n_ew_slots, null_ew = n_ns_slots, null_ns
    else:
        # Dense player indexes per direction (N+S share one map, E+W another).
        (idx_n_arr, idx_s_arr), n_ns_slots, null_ns = _elo_dense_ids(
            [df_sorted["Player_ID_N"], df_sorted["Player_ID_S"]]
        )
        (idx_e_arr, idx_w_arr), n_ew_slots, null_ew = _elo_dense_ids(
            [df_sorted["Player_ID_E"], df_sorted["Player_ID_W"]]
        )

    # Outputs (indexed by ORIGINAL row position)
    R_N_Before = np.empty(n_rows, dtype=np.float32)
    R_S_Before = np.empty(n_rows, dtype=np.float32)
    R_E_Before = np.empty(n_rows, dtype=np.float32)
    R_W_Before = np.empty(n_rows, dtype=np.float32)
    E_NS = np.empty(n_rows, dtype=np.float32)
    E_EW = np.empty(n_rows, dtype=np.float32)
    R_N_after = np.empty(n_rows, dtype=np.float32)
    R_S_after = np.empty(n_rows, dtype=np.float32)
    R_E_after = np.empty(n_rows, dtype=np.float32)
    R_W_after = np.empty(n_rows, dtype=np.float32)
    N_N = np.empty(n_rows, dtype=np.int32)
    N_S = np.empty(n_rows, dtype=np.int32)
    N_E = np.empty(n_rows, dtype=np.int32)
    N_W = np.empty(n_rows, dtype=np.int32)
    Field_Stdev_NS_Player = np.empty(n_rows, dtype=np.float32)
    Field_Stdev_EW_Player = np.empty(n_rows, dtype=np.float32)
    # New (Zubatch fix): per-board same-direction partnership-rating MEAN.
    # Output as a diagnostic alongside Field_Stdev_*_Player.
    Field_Mean_NS_Player = np.empty(n_rows, dtype=np.float32)
    Field_Mean_EW_Player = np.empty(n_rows, dtype=np.float32)

    # K-dampening seeds. Same caller-override-then-auto pattern as the pair
    # function. Player-level Elo stdev is naturally about half the pair stdev,
    # so the auto-derived value tends to be smaller — pass an explicit seed
    # from the previous-run parquet for best behaviour.
    if global_stdev_ns is None:
        global_stdev_ns = _global_stdev_seed(df_sorted, "Elo_R_N_Before")
    if global_stdev_ew is None:
        global_stdev_ew = _global_stdev_seed(df_sorted, "Elo_R_E_Before")
    event_mp_scale = _event_mp_limit_scale_array(df_sorted, n_rows)
    logger.info(
        "compute_player_matchpoint_elo_ratings: K-dampening seeds "
        f"global_stdev_ns={global_stdev_ns:.2f} global_stdev_ew={global_stdev_ew:.2f}; "
        f"field-strength anchors z_full={FIELD_STRENGTH_Z_FULL} z_floor={FIELD_STRENGTH_Z_FLOOR} "
        f"k_min={FIELD_STRENGTH_K_MIN} pop_mean={initial_rating}; "
        f"event_mp_limit_scale={'strata_bucket' if 'strata_bucket' in df_sorted.columns else 'absent→1.0'} "
        f"map={EVENT_MP_LIMIT_K_SCALE}"
    )

    # Processing order: (Date, session_id, Board) — same as pair function.
    proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes, board_f = _elo_session_layout(df_sorted)
    max_len = int((sess_ends - sess_starts).max()) if sess_starts.size else 0

    start_ns = np.full(n_ns_slots, initial_rating, dtype=np.float32)
    start_ew = start_ns if merged else np.full(n_ew_slots, initial_rating, dtype=np.float32)
    if start_rating_cols is not None:
        # Each slot starts from its first non-null start value in processing order.
        rank = np.empty(n_rows, dtype=np.int64)
        rank[proc_order] = np.arange(n_rows, dtype=np.int64)
        idx_by_seat = {"N": idx_n_arr, "S": idx_s_arr, "E": idx_e_arr, "W": idx_w_arr}
        groups = [("NSEW", start_ns)] if merged else [("NS", start_ns), ("EW", start_ew)]
        for seats, target in groups:
            idx_parts, val_parts, rank_parts = [], [], []
            for seat in seats:
                vals = df_sorted[start_rating_cols["NSEW".index(seat)]].cast(pl.Float64).to_numpy()
                ok = np.isfinite(vals)
                idx_parts.append(idx_by_seat[seat][ok])
                val_parts.append(vals[ok])
                rank_parts.append(rank[ok])
            idx_all = np.concatenate(idx_parts)
            if idx_all.size == 0:
                continue
            order = np.argsort(np.concatenate(rank_parts), kind="stable")
            uniq, first = np.unique(idx_all[order], return_index=True)
            target[uniq] = np.concatenate(val_parts)[order][first].astype(np.float32)
        for target, null_slot in ((start_ns, null_ns), (start_ew, null_ew)):
            if null_slot >= 0:
                target[null_slot] = initial_rating

    # Per-session loop, compiled with numba (see _elo_player_kernel).
    _elo_ensure_jit()
    _elo_player_kernel(
        proc_order, sess_starts, sess_ends, sess_codes, use_seen, n_codes,
        board_f, idx_n_arr, idx_s_arr, idx_e_arr, idx_w_arr, pct_ns, skip_nan, scale, event_mp_scale,
        n_ns_slots, n_ew_slots, null_ns, null_ew, max_len,
        float(initial_rating), float(k_base), int(provisional_boost_until), float(elo_scale),
        float(score_amplifier), float(min_rating), float(max_rating),
        float(global_stdev_ns), float(global_stdev_ew), _elo_anchors(),
        float(boost), bool(merged), start_ns, start_ew, float(k_decay_n0), float(k_floor),
        R_N_Before, R_S_Before, R_E_Before, R_W_Before, E_NS, E_EW,
        R_N_after, R_S_after, R_E_after, R_W_after,
        N_N, N_S, N_E, N_W,
        Field_Stdev_NS_Player, Field_Stdev_EW_Player, Field_Mean_NS_Player, Field_Mean_EW_Player,
    )

    # Set ratings to None where session count is below threshold.
    R_N_final = np.where(N_N < minimum_sessions, np.nan, R_N_after)
    R_S_final = np.where(N_S < minimum_sessions, np.nan, R_S_after)
    R_E_final = np.where(N_E < minimum_sessions, np.nan, R_E_after)
    R_W_final = np.where(N_W < minimum_sessions, np.nan, R_W_after)
    R_N_before_final = np.where(N_N < minimum_sessions, np.nan, R_N_Before)
    R_S_before_final = np.where(N_S < minimum_sessions, np.nan, R_S_Before)
    R_E_before_final = np.where(N_E < minimum_sessions, np.nan, R_E_Before)
    R_W_before_final = np.where(N_W < minimum_sessions, np.nan, R_W_Before)

    return pl.DataFrame({
        "Elo_R_N_Before": R_N_before_final,
        "Elo_R_E_Before": R_E_before_final,
        "Elo_R_S_Before": R_S_before_final,
        "Elo_R_W_Before": R_W_before_final,
        "Elo_E_NS": E_NS,
        "Elo_E_EW": E_EW,
        "Elo_R_N": R_N_final,
        "Elo_R_E": R_E_final,
        "Elo_R_S": R_S_final,
        "Elo_R_W": R_W_final,
        "Elo_N_N": N_N,
        "Elo_N_E": N_E,
        "Elo_N_S": N_S,
        "Elo_N_W": N_W,
        "Field_Stdev_NS_Player": Field_Stdev_NS_Player,
        "Field_Stdev_EW_Player": Field_Stdev_EW_Player,
        "Field_Mean_NS_Player": Field_Mean_NS_Player,
        "Field_Mean_EW_Player": Field_Mean_EW_Player,
    })


def compute_event_start_end_elo_columns(df_sorted: pl.DataFrame) -> pl.DataFrame:
    """Add constant per-session Elo columns for each seat and pair.

    Purpose:
    - Calculate event-level Elo ratings for players and pairs at session start and end
    - Propagate constant rating values across all boards within each session
    - Support session-level rating analysis and progression tracking
    - Enable before/after event rating comparisons for performance assessment

    Parameters:
    - df_sorted: Sorted DataFrame ('Date','session_id','Round','Board') containing board-level Elo rating data

    Input columns:
    - `Elo_R_{N|S|E|W}_Before`: Pre-board player ratings
    - `Elo_R_{N|S|E|W}_After`: Post-board player ratings  
    - `Elo_R_{NS|EW}_Before`: Pre-board pair ratings
    - `Elo_R_{NS|EW}_After`: Post-board pair ratings
    - `session_id`: session identifier

    Output columns:
    - `Elo_R_{N|S|E|W}_EventStart`: Player rating at session start (pl.Float32)
    - `Elo_R_{N|S|E|W}_EventEnd`: Player rating at session end (pl.Float32)
    - `Elo_R_{NS|EW}_EventStart`: Pair rating at session start (pl.Float32)
    - `Elo_R_{NS|EW}_EventEnd`: Pair rating at session end (pl.Float32)

    Returns:
    - DataFrame with added event-level Elo columns propagated across all session boards
    """
    t = time.time()

    # Player start
    seat_before_cols = {
        "N": ("Player_ID_N", "Elo_R_N_Before", "Elo_R_N_EventStart"),
        "S": ("Player_ID_S", "Elo_R_S_Before", "Elo_R_S_EventStart"),
        "E": ("Player_ID_E", "Elo_R_E_Before", "Elo_R_E_EventStart"),
        "W": ("Player_ID_W", "Elo_R_W_Before", "Elo_R_W_EventStart"),
    }
    for _, (pid_col, before_col, out_col) in seat_before_cols.items():
        if pid_col in df_sorted.columns and before_col in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(before_col).first().over(["session_id", pid_col]).alias(out_col)
            )

    # Pair start and end are taken per pair, and a pair is its two player ids:
    # the key the pair Elo itself rates (_pair_elo_frame). Pair_Number repeats
    # in every section of a session, so grouping by it gave every pair with
    # that number the rating of whichever of them came first (start) or last
    # (end) in the frame. Found 2026-11-15: 31% of ACBL tournament rows had
    # another pair's session-start rating, and it was NaN where that other
    # pair had an unknown player. Pair_Number stays the fallback when the
    # player ids are absent, as in _pair_elo_frame. Rows without a pair key
    # (an unknown player) form one group per session and keep the unrated
    # value those rows already have.
    has_player_ids = all(
        c in df_sorted.columns
        for c in ("Player_ID_N", "Player_ID_S", "Player_ID_E", "Player_ID_W")
    )
    if has_player_ids:
        df_sorted = df_sorted.with_columns(
            _Elo_Pair_Key_NS=pair_key_expr("Player_ID_N", "Player_ID_S"),
            _Elo_Pair_Key_EW=pair_key_expr("Player_ID_E", "Player_ID_W"),
        )
        pair_group_ns, pair_group_ew = "_Elo_Pair_Key_NS", "_Elo_Pair_Key_EW"
    else:
        pair_group_ns, pair_group_ew = "Pair_Number_NS", "Pair_Number_EW"

    # Pair start
    pair_before_cols = {
        "NS": (pair_group_ns, "Elo_R_NS_Before", "Elo_R_NS_EventStart"),
        "EW": (pair_group_ew, "Elo_R_EW_Before", "Elo_R_EW_EventStart"),
    }
    for _, (pair_col, before_col, out_col) in pair_before_cols.items():
        if pair_col in df_sorted.columns and before_col in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(before_col).first().over(["session_id", pair_col]).alias(out_col)
            )

    # Player end
    seat_after_cols = {
        "N": ("Player_ID_N", "Elo_R_N", "Elo_R_N_EventEnd"),
        "S": ("Player_ID_S", "Elo_R_S", "Elo_R_S_EventEnd"),
        "E": ("Player_ID_E", "Elo_R_E", "Elo_R_E_EventEnd"),
        "W": ("Player_ID_W", "Elo_R_W", "Elo_R_W_EventEnd"),
    }
    for _, (pid_col, after_col, out_col) in seat_after_cols.items():
        if pid_col in df_sorted.columns and after_col in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(after_col).last().over(["session_id", pid_col]).alias(out_col)
            )

    # Pair end
    pair_after_cols = {
        "NS": (pair_group_ns, "Elo_R_NS", "Elo_R_NS_EventEnd"),
        "EW": (pair_group_ew, "Elo_R_EW", "Elo_R_EW_EventEnd"),
    }
    for _, (pair_col, after_col, out_col) in pair_after_cols.items():
        if pair_col in df_sorted.columns and after_col in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(after_col).last().over(["session_id", pair_col]).alias(out_col)
            )

    if has_player_ids:
        df_sorted = df_sorted.drop("_Elo_Pair_Key_NS", "_Elo_Pair_Key_EW")

    logger.info(f"Event start/end Elo columns: {time.time()-t:.3f} seconds")
    return df_sorted


def compute_matchpoint_elo_ratings(
    df: pl.DataFrame,
    *,
    initial_rating: float = 1500.0,
    k_base: float = 24.0,
    provisional_boost_until: int = 100,
    minimum_sessions: int = 10,
    elo_scale: float = 400.0,
    score_amplifier: float = 1.0,
    pair_global_stdev_ns: float | None = None,
    pair_global_stdev_ew: float | None = None,
    player_global_stdev_ns: float | None = None,
    player_global_stdev_ew: float | None = None,
) -> pl.DataFrame:
    """Compute matchpoint Elo ratings for players and pairs.

    Purpose:
    - Calculate Elo ratings for players and pairs based on matchpoint results
    - Propagate Elo ratings across all boards within each session
    - Support session-level rating analysis and progression tracking
    - Enable before/after event rating comparisons for performance assessment

    Parameters:
    - df: Polars DataFrame containing board-level Elo rating data
    - initial_rating: Starting Elo rating for all entities (default 1500.0)
    - k_base: Base K-factor for rating adjustments (default 24.0)
    - provisional_boost_until: Number of boards before reducing K-factor (default 100)
    - minimum_sessions: Minimum sessions required for non-None rating (default 10)
    - elo_scale: Elo scale parameter for expected score calculation (default 400.0)
    - score_amplifier: Multiplier for score differences around 0.5 (default 1.0)

    Input columns:
    - `session_id`: session identifier
    - `Pct_NS`: percentage of matchpoints won by North-South
    - `MP_Top`: matchpoint top

    Output columns:
    
    From compute_pair_matchpoint_elo_ratings():
    - `Elo_R_NS_Before`, `Elo_R_EW_Before`: Pair ratings before the board (pl.Float32, None if < minimum_sessions)
    - `Elo_E_NS`, `Elo_E_EW`: Expected scores based on pair rating difference (pl.Float32)
    - `Elo_R_NS`, `Elo_R_EW`: Pair ratings after the board (pl.Float32, None if < minimum_sessions)
    - `Elo_N_NS`, `Elo_N_EW`: Number of sessions played by each pair (pl.Int32)
    - `Elo_Delta_Before`, `Elo_Delta_After`: Rating differences NS minus EW (pl.Float32)
    
    From compute_player_matchpoint_elo_ratings():
    - `Elo_R_N_Before`, `Elo_R_S_Before`, `Elo_R_E_Before`, `Elo_R_W_Before`: Player ratings before the board (pl.Float32, None if < minimum_sessions)
    - `Elo_E_NS`, `Elo_E_EW`: Expected scores from partnership ratings (pl.Float32)
    - `Elo_R_N`, `Elo_R_S`, `Elo_R_E`, `Elo_R_W`: Player ratings after the board (pl.Float32, None if < minimum_sessions)
    - `Elo_N_N`, `Elo_N_S`, `Elo_N_E`, `Elo_N_W`: Number of sessions played by each player (pl.Int32)
    
    From compute_event_start_end_elo_columns():
    - `Elo_R_N_EventStart`, `Elo_R_S_EventStart`, `Elo_R_E_EventStart`, `Elo_R_W_EventStart`: Player ratings at session start (pl.Float32)
    - `Elo_R_N_EventEnd`, `Elo_R_S_EventEnd`, `Elo_R_E_EventEnd`, `Elo_R_W_EventEnd`: Player ratings at session end (pl.Float32)
    - `Elo_R_NS_EventStart`, `Elo_R_EW_EventStart`: Pair ratings at session start (pl.Float32)
    - `Elo_R_NS_EventEnd`, `Elo_R_EW_EventEnd`: Pair ratings at session end (pl.Float32)

    Returns:
    - Polars DataFrame with added matchpoint Elo rating columns (36 total columns: 10 pair + 14 player + 12 event-level)
    """

    # Imported here: mlBridgeAugmentLib imports this module.
    from mlBridge.mlBridgeAugmentLib import add_board_matchpoint_top, add_percentage_scores

    if 'MP_Top' not in df.columns:
        df = add_board_matchpoint_top(df)

    if 'Pct_NS' not in df.columns:
        df = add_percentage_scores(df)

    # Pair and player Elo are independent: run them in two threads (the numba
    # kernels release the GIL), then attach columns in the old order (pair
    # first, then player, whose Elo_E_NS/EW replace the pair ones).
    common = dict(
        initial_rating=initial_rating,
        k_base=k_base,
        provisional_boost_until=provisional_boost_until,
        minimum_sessions=minimum_sessions,
        elo_scale=elo_scale,
        score_amplifier=score_amplifier,
    )
    _elo_ensure_jit()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        pair_future = ex.submit(
            _pair_elo_frame, df, **common,
            global_stdev_ns=pair_global_stdev_ns, global_stdev_ew=pair_global_stdev_ew,
        )
        player_future = ex.submit(
            _player_elo_frame, df, **common,
            global_stdev_ns=player_global_stdev_ns, global_stdev_ew=player_global_stdev_ew,
        )
        pair_out = pair_future.result()
        player_out = player_future.result()
    df = _elo_attach(df, pair_out, True)
    df = _elo_attach(df, player_out, True)

    # takes 30s. Adds 12 columns.
    df = compute_event_start_end_elo_columns(
        df, # select minimal columns
    )

    return df
