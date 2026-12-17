"""EVE real-blink statistics for calibrating synthetic degradation (Proposal §9.1).

Scans a sample of EVE h5 annotation files, derives blink episodes from pupil
validity, and writes the calibrated episode-length range into
configs/degradation/blink_calibrated_occ.yaml.

Usage: python scripts/01b_blink_stats_eve.py [--subjects 8] [--steps-per-subject 10]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from tugaze.data.eve import FPS, list_steps, load_step_annotations
from tugaze.data.degradations import blink_episode_stats

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=8)
    ap.add_argument("--steps-per-subject", type=int, default=10)
    args = ap.parse_args()

    splits = json.loads((ROOT / "splits" / "eve_splits.json").read_text())
    train = splits["splits"]["train"][: args.subjects]
    masks, fps_all = [], []
    for s in train:
        steps = list_steps(s)[: args.steps_per_subject]
        for st in steps:
            ann = load_step_annotations(st, "basler")
            masks.append(~ann["blink_mask"] & ann["valid_mask"])
        fps_all.append(FPS["basler"])
        print(f"{s}: {len(steps)} steps scanned", flush=True)
    stats = blink_episode_stats(masks, fps=FPS["basler"])
    print("blink stats:", json.dumps(stats, indent=2))

    cfg_path = ROOT / "configs" / "degradation" / "blink_calibrated_occ.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["episode_len"] = stats["suggested_episode_len"]
    cfg["calibration"] = {k: v for k, v in stats.items() if k != "suggested_episode_len"}
    cfg_path.write_text(yaml.safe_dump(cfg))
    print(f"updated {cfg_path}")


if __name__ == "__main__":
    main()
