"""Two synthetic slots for checking inference without a recording."""

import argparse
import json

import numpy as np

from . import DEFAULT_MODEL, MODELS
from .features import CLIP_FEATS, ROUND_FEATS, TRAJ_FEATS
from .inputs import validate_features
from .predict import predict


def synthetic_match():
    """两个模拟席位，第一个含交火片段，第二个无片段。"""
    meta = dict(
        version="v1", map_name="de_mirage", tick_s=1 / 64, traj_step=8,
        slot_team_first=[2, 3], weapon_vocab=[""], traj_feats=TRAJ_FEATS,
        clip_feats=CLIP_FEATS, round_feats=ROUND_FEATS, sigs=["fake-a", "fake-b"],
    )
    traj = np.zeros((2, 128, 30), np.float16)
    traj[:, :, 13] = 1
    traj[1, 64:, 13] = 0
    traj[:, :, 26] = np.repeat([0, 1], 64)
    rounds = np.zeros((2, 2, 32), np.float32)
    rounds[:, :, 0] = 1
    rounds[0, 0, 3] = 1
    arrays = dict(
        traj=traj, traj_weapon=np.zeros((2, 128), np.int16), rounds=rounds,
        clips=np.zeros((8, 30), np.float16), clip_weapon=np.zeros(8, np.int16),
        clip_index=np.array([[0, 0, 8, 0]], np.int32),
    )
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    args = parser.parse_args()
    arrays, meta = synthetic_match()
    validate_features(arrays, meta)
    rows = predict(arrays, meta, {}, model_name=args.model)
    print(json.dumps(dict(synthetic=True, model=args.model, players=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
