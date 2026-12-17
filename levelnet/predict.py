"""v1 的确定性推理，训练时的随机回合裁剪在这里关闭。"""

import json
from pathlib import Path

import numpy as np
import torch

from . import DEFAULT_MODEL, MODELS
from .inputs import ARRAYS
from .model import (
    CLIP_LEN, CLIP_YAW, ELO_MU, ELO_SD, MAXC, MAXR, MAXW, REL_SD,
    TRAJ_ROUND, TRAJ_YAW, WIN, LevelNet, yaw_to_sincos,
)

MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"


def predict(arrays, meta, display, *, model_name=DEFAULT_MODEL):
    """输入由 read_match 校验。display 中的昵称只在模型算完后附加。"""
    if model_name not in MODELS:
        raise ValueError("未知的 v1 权重版本")
    model_dir = MODEL_ROOT / model_name
    norm_raw = json.loads((model_dir / "norm.json").read_text(encoding="utf-8"))
    norm = {k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in norm_raw.items()}
    wv = json.loads((model_dir / "weapons.json").read_text(encoding="utf-8"))

    def normalize(x, key):
        mu, sd = norm[key]
        x = (x - mu) / sd
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -10, 10).astype(np.float32)

    traj, tw, clips, cw, ci, rounds = (arrays[key] for key in ARRAYS)
    lut = np.array([0] + [wv.get(w, 0) for w in meta["weapon_vocab"]], dtype=np.int64)
    starts = np.cumsum(np.r_[0, ci[:, 2]])[:-1] if len(ci) else np.zeros(0, np.int64)

    items = []
    for k, team in enumerate(meta["slot_team_first"]):
        t = yaw_to_sincos(traj[k].astype(np.float32), TRAJ_YAW)
        nw = t.shape[0] // WIN
        t = t[:nw * WIN].reshape(nw, WIN, -1)
        w = lut[tw[k][:nw * WIN].astype(np.int64) + 1].reshape(nw, WIN)
        wr = np.nan_to_num(t[:, WIN // 2, TRAJ_ROUND + 1], nan=0).astype(np.int64)
        # yaw 变为正弦和余弦两列，alive 由原始列 13 移至 14。
        alive = np.nan_to_num(t[:, :, 14]).max(axis=1) > 0
        keep = np.nonzero(alive)[0]
        if len(keep) > MAXW:
            keep = keep[np.linspace(0, len(keep) - 1, MAXW).astype(int)]

        mine = np.flatnonzero(ci[:, 0] == k)
        if len(mine) > MAXC:
            mine = mine[np.linspace(0, len(mine) - 1, MAXC).astype(int)]
        cx = np.zeros((len(mine), CLIP_LEN, clips.shape[1] + 1), np.float32)
        cwx = np.zeros((len(mine), CLIP_LEN), np.int64)
        cm = np.zeros((len(mine), CLIP_LEN), bool)
        for j, idx in enumerate(mine):
            st, ln = int(starts[idx]), int(ci[idx, 2])
            cx[j, :ln] = yaw_to_sincos(clips[st:st + ln].astype(np.float32), CLIP_YAW)
            cwx[j, :ln] = lut[cw[st:st + ln].astype(np.int64) + 1]
            cm[j, :ln] = True
        rr = rounds[k]
        items.append(dict(
            slot=k, team=team,
            win=normalize(t[keep], "traj"), win_w=w[keep], win_r=np.clip(wr[keep], 0, MAXR - 1),
            clip=normalize(cx, "clip") * cm[..., None], clip_w=cwx, clip_m=cm,
            clip_r=np.clip(ci[mine, 3], 0, MAXR - 1).astype(np.int64),
            rnd=normalize(rr.astype(np.float32), "rounds"), rnd_m=rr[:, 0] > 0,
            kills=int(rr[:, 3].sum()), deaths=int(rr[:, 5].sum()), dmg=int(rr[:, 8].sum()),
            n_win=len(keep), n_clip=len(mine),
        ))

    # 每场独立构造一个批次。补齐部分由掩码排除，模型不会跨席位做注意力。
    B = len(items)
    W = max(1, max(len(x["win"]) for x in items))
    C = max(1, max(len(x["clip"]) for x in items))
    R = max(1, max(len(x["rnd"]) for x in items))
    fw, fc, fr = norm["traj"][0].shape[0], norm["clip"][0].shape[0], norm["rounds"][0].shape[0]

    o = dict(
        win=torch.zeros(B, W, WIN, fw), win_w=torch.zeros(B, W, WIN, dtype=torch.long),
        win_r=torch.zeros(B, W, dtype=torch.long), win_m=torch.zeros(B, W, dtype=torch.bool),
        clip=torch.zeros(B, C, CLIP_LEN, fc), clip_w=torch.zeros(B, C, CLIP_LEN, dtype=torch.long),
        clip_tm=torch.zeros(B, C, CLIP_LEN, dtype=torch.bool), clip_r=torch.zeros(B, C, dtype=torch.long),
        clip_m=torch.zeros(B, C, dtype=torch.bool),
        rnd=torch.zeros(B, R, fr), rnd_m=torch.zeros(B, R, dtype=torch.bool),
    )
    for i, x in enumerate(items):
        n = len(x["win"])
        if n:
            o["win"][i, :n] = torch.from_numpy(x["win"])
            o["win_w"][i, :n] = torch.from_numpy(x["win_w"])
            o["win_r"][i, :n] = torch.from_numpy(x["win_r"])
            o["win_m"][i, :n] = True
        n = len(x["clip"])
        if n:
            o["clip"][i, :n] = torch.from_numpy(x["clip"])
            o["clip_w"][i, :n] = torch.from_numpy(x["clip_w"])
            o["clip_tm"][i, :n] = torch.from_numpy(x["clip_m"])
            o["clip_r"][i, :n] = torch.from_numpy(x["clip_r"])
            o["clip_m"][i, :n] = True
        n = len(x["rnd"])
        o["rnd"][i, :n] = torch.from_numpy(x["rnd"])
        o["rnd_m"][i, :n] = torch.from_numpy(x["rnd_m"])

    model = LevelNet(fw, fc, fr, len(wv))
    sd = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    with torch.inference_mode():
        preds = model(o).numpy()

    if not np.isfinite(preds).all():
        raise ValueError("模型输出含非有限值")
    results = []
    for x, (a, r) in zip(items, preds):
        slot = x["slot"]
        result = {
            "slot": slot,
            "team_first": {2: "T", 3: "CT"}.get(x["team"]),
            "pred_elo": round(float(a * ELO_SD + ELO_MU), 1),
            "pred_rel": round(float(r * REL_SD), 1),
            "kills": x["kills"],
            "deaths": x["deaths"],
            "dmg": x["dmg"],
            "n_win": x["n_win"],
            "n_clip": x["n_clip"],
        }
        if slot in display:
            result["name"] = display[slot]
        results.append(result)
    return sorted(results, key=lambda row: row["pred_elo"], reverse=True)
