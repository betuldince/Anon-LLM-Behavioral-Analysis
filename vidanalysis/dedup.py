"""Motion-adaptive frame dedup.

Drops near-identical consecutive frames, keeps more where the scene changes, and
never lets a gap between kept frames exceed `max_gap_seconds` so a brief event
can't hide inside a static stretch. 
"""
import numpy as np

from .frames import Frame


def _signature(image, sig_size):
    g = image.convert("L").resize((sig_size, sig_size))
    return np.asarray(g, dtype=np.float32) / 255.0


def dedup(frames, cfg):
    """Return (kept_frames, manifest).

    manifest = {
        "sampled": int, "kept": int,
        "motion": [(t_seconds, diff), ...] aligned with kept_frames,
        "thin_ts": [t_seconds, ...]  # kept only to satisfy the max-gap floor
    }
    """
    n = len(frames)
    if n == 0:
        return [], {"sampled": 0, "kept": 0, "motion": [], "thin_ts": []}
    if n == 1:
        return list(frames), {"sampled": 1, "kept": 1,
                              "motion": [(frames[0].t_seconds, 0.0)], "thin_ts": []}

    sigs = [_signature(f.image, cfg.sig_size) for f in frames]
    kept = [0]
    motion = {0: 0.0}
    thin = set()
    force_next = False

    for i in range(1, n):
        last = kept[-1]
        diff = float(np.mean(np.abs(sigs[i] - sigs[last])))
        gap = frames[i].t_seconds - frames[last].t_seconds
        keep = False
        thin_keep = False
        if force_next:
            keep = True
            force_next = False
        elif diff >= cfg.drop_threshold:
            keep = True
        elif gap >= cfg.max_gap_seconds:
            keep = True
            thin_keep = True
        if keep:
            kept.append(i)
            motion[i] = diff
            if thin_keep:
                thin.add(i)
            if diff >= cfg.burst_threshold:
                force_next = True

    if kept[-1] != n - 1:  # always anchor the final frame
        kept.append(n - 1)
        motion[n - 1] = float(np.mean(np.abs(sigs[n - 1] - sigs[kept[-2]])))

    kept = _enforce_bounds(kept, motion, thin, n, cfg)

    kept_frames = [frames[i] for i in kept]
    return kept_frames, {
        "sampled": n,
        "kept": len(kept_frames),
        "motion": [(frames[i].t_seconds, motion.get(i, 0.0)) for i in kept],
        "thin_ts": sorted(frames[i].t_seconds for i in kept if i in thin),
    }


def _enforce_bounds(kept, motion, thin, n, cfg):
    # Backfill toward min_kept with uniformly spaced frames.
    if len(kept) < cfg.min_kept and n >= cfg.min_kept:
        target = min(cfg.min_kept, n)
        want = {int(round(x)) for x in np.linspace(0, n - 1, target)}
        for idx in sorted(set(kept) | want):
            motion.setdefault(idx, 0.0)
        kept = sorted(set(kept) | want)
 
    if len(kept) > cfg.max_kept:
        endpoints = {0, len(kept) - 1}
        order = [j for j in range(len(kept)) if j not in endpoints]
        # Drop non-thin low-motion frames first, thin frames only if still over.
        order.sort(key=lambda j: (kept[j] in thin, motion.get(kept[j], 0.0)))
        drop = set(order[:max(0, len(kept) - cfg.max_kept)])
        kept = [kept[j] for j in range(len(kept)) if j not in drop]
    return kept
