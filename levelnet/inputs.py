"""v1 特征载入及输入边界检查。"""

import json
from pathlib import Path

import numpy as np

from .features import (
    TRAJ_FEATS, CLIP_FEATS, ROUND_FEATS, CLIP_MAX, TICKRATE, TRAJ_STEP,
    parse_demo, validate_map,
)

ARRAYS = ("traj", "traj_weapon", "clips", "clip_weapon", "clip_index", "rounds")


def read_match(path: Path, *, map_name=None, names=False):
    if not path.is_file():
        raise ValueError("找不到输入文件")
    if path.suffix.lower() == ".dem":
        if map_name is not None:
            raise ValueError("DEM 自动读取地图，--map 仅适用于 NPZ")
        arrays, meta, display = parse_demo(path, names=names)
    elif path.suffix.lower() == ".npz":
        if names:
            raise ValueError("--names 仅适用于原始 DEM 录像")
        with np.load(path, allow_pickle=False) as z:
            if not set(ARRAYS + ("meta",)).issubset(z.files):
                raise ValueError("缺少 v1 特征数组")
            meta = json.loads(z["meta"].tobytes())
            if not isinstance(meta, dict):
                raise ValueError("无效的 NPZ 元数据")
            # 显式声明不能覆盖归档中已知的地图。
            validate_map(meta.get("map_name") or map_name)
            if map_name:
                validate_map(map_name)
            arrays = {k: z[k] for k in ARRAYS}
        display = {}
    else:
        raise ValueError("只接受 .dem 录像或 v1 .npz 特征文件")
    validate_features(arrays, meta)
    # 旧版训练缓存可能还含有席位摘要等关联字段。推理接口只传递必要信息。
    return arrays, {key: meta[key] for key in ("slot_team_first", "weapon_vocab")}, display


def validate_features(arrays, meta):
    if meta.get("version") != "v1" or meta.get("traj_step") != TRAJ_STEP:
        raise ValueError("仅支持 v1 格式的 8 Hz 轨迹")
    if not np.isclose(meta.get("tick_s", 0), 1 / TICKRATE, rtol=0.01):
        raise ValueError("仅支持 64 tick 录像")
    for key, expected in (("traj_feats", TRAJ_FEATS), ("clip_feats", CLIP_FEATS),
                          ("round_feats", ROUND_FEATS)):
        if meta.get(key) != expected:
            raise ValueError(f"特征顺序或内容不匹配（{key}）")
    t, tw, c, cw, ci, r = (arrays[key] for key in ARRAYS)
    if any(x.dtype.kind not in "fiu" for x in (t, c, r)) or any(
            x.dtype.kind not in "iu" for x in (tw, cw, ci)):
        raise ValueError("特征或索引类型不匹配")
    if (t.ndim != 3 or not 2 <= len(t) <= 14 or t.shape[2] != len(TRAJ_FEATS)
            or t.shape[1] < 64 or t.shape[:2] != tw.shape
            or len(meta.get("slot_team_first", [])) != len(t)):
        raise ValueError("轨迹或席位维度不匹配")
    if (r.ndim != 3 or len(r) != len(t) or not 1 <= r.shape[1] <= 256
            or r.shape[2] != len(ROUND_FEATS) or not np.isfinite(r[:, :, [3, 5, 8]]).all()):
        raise ValueError("回合特征不匹配")
    if (c.ndim != 2 or c.shape[1] != len(CLIP_FEATS) or cw.shape != (len(c),)
            or ci.ndim != 2 or ci.shape[1] != 4 or np.any(ci[:, 0] < 0)
            or np.any(ci[:, 0] >= len(t)) or np.any(ci[:, 2] < 1)
            or np.any(ci[:, 2] > CLIP_MAX) or ci[:, 2].sum() != len(c)):
        raise ValueError("交火片段或索引不匹配")
    vocab = meta.get("weapon_vocab")
    if not isinstance(vocab, list) or not all(isinstance(w, str) for w in vocab):
        raise ValueError("缺少合法的游戏物品词表")
    for ids in (tw, cw):
        if ids.size and (ids.min() < -1 or ids.max() >= len(vocab)):
            raise ValueError("游戏物品索引越界")
