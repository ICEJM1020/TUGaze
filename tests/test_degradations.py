"""Degradation tests: label preservation (images only), episode metadata, calibration."""
import numpy as np

from tugaze.data.degradations import (DegradationConfig, DegradationEpisodeScheduler,
                                      apply_degradation, blink_episode_stats)


def _imgs(seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.integers(0, 255, (s, s, 3), dtype=np.uint8)
            for k, s in (("left_eye", 112), ("right_eye", 112), ("face", 224))}


def test_episode_metadata_and_lengths():
    cfg = DegradationConfig(occ_rate=0.2, illum_rate=0.2, episode_len=(5, 8))
    sch = DegradationEpisodeScheduler(cfg, np.random.default_rng(0))
    meta = np.array([sch.step() for _ in range(500)])
    assert set(np.unique(meta[:, 0])) <= {0, 1, 2}
    assert {1, 2} <= set(np.unique(meta[:, 0]))          # both types occur
    # episode length = max frames_since_onset + 1 per episode; bounded by cfg range
    ep_len = {}
    for t, (dt, sev, since) in enumerate(meta):
        if dt:
            ep_len[(dt, t - since)] = since + 1
    # exclude a final episode truncated by the 500-frame window
    completed = {k: L for k, L in ep_len.items() if k[1] + 8 <= 500}
    assert all(5 <= L <= 8 for L in completed.values())
    assert set(np.unique(meta[meta[:, 0] > 0, 1])) <= {1, 2, 3}


def test_apply_degradation_shapes_and_labels():
    imgs = _imgs()
    out = apply_degradation(imgs, 1, 2, np.random.default_rng(1), DegradationConfig())
    assert all(out[k].shape == imgs[k].shape and out[k].dtype == np.uint8 for k in imgs)
    assert not np.array_equal(out["left_eye"], imgs["left_eye"]) or \
           not np.array_equal(out["right_eye"], imgs["right_eye"])
    # occlusion must also hit the face crop's eye band (no cue leakage)
    fh = imgs["face"].shape[0]
    band = slice(int(0.25 * fh), int(0.55 * fh))
    assert not np.array_equal(out["face"][band], imgs["face"][band])
    assert np.array_equal(out["face"][: int(0.2 * fh)], imgs["face"][: int(0.2 * fh)])
    out2 = apply_degradation(imgs, 2, 2, np.random.default_rng(1), DegradationConfig())
    assert all(not np.array_equal(out2[k], imgs[k]) for k in imgs)  # illum touches all
    assert apply_degradation(imgs, 0, 0, np.random.default_rng(1), DegradationConfig()) is imgs


def test_blink_episode_stats():
    masks = []
    for seed in range(5):
        m = np.ones(1000, bool)
        m[100:110] = False; m[500:520] = False
        masks.append(m)
    stats = blink_episode_stats(masks, fps=30.0)
    assert stats["n_episodes"] == 10
    assert stats["len_median_frames"] >= 10
    assert stats["suggested_episode_len"][0] <= stats["suggested_episode_len"][1]
