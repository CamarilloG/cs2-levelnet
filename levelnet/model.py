"""Mirage v1 的 CPU 推理网络与预处理常量。"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

WIN = 64
MAXW = 320
CLIP_LEN = 320
MAXC = 96
MAXR = 48
ELO_MU, ELO_SD = 1800.0, 350.0
REL_SD = 200.0
TRAJ_YAW, CLIP_YAW, TRAJ_ROUND = 6, 2, 26


def yaw_to_sincos(x: np.ndarray, col: int) -> np.ndarray:
    y = np.deg2rad(x[..., col].astype(np.float32))
    return np.concatenate([x[..., :col], np.sin(y)[..., None], np.cos(y)[..., None], x[..., col + 1:]], axis=-1)


class SeqEnc(nn.Module):
    """编码轨迹窗口或交火片段，时序池化时排除片段末尾的填充。"""

    def __init__(self, fin, d, nw, n_down):
        super().__init__()
        self.wemb = nn.Embedding(nw + 1, 16)
        self.inp = nn.Linear(fin + 16, d)
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(d, d, 5, stride=2, padding=2), nn.GELU(), nn.GroupNorm(8, d))
                                    for _ in range(n_down)])
        self.out = nn.Linear(2 * d, d)

    def forward(self, x, w, m=None):
        h = self.inp(torch.cat([x, self.wemb(w)], -1)).transpose(1, 2)
        mm = m.float().unsqueeze(1) if m is not None else None
        for c in self.convs:
            h = c(h)
            if mm is not None:
                mm = F_.max_pool1d(mm, 2, 2, ceil_mode=True)[..., :h.shape[-1]]
                h = h * mm
        if mm is None:
            mean, mx = h.mean(-1), h.amax(-1)
        else:
            cnt = mm.sum(-1).clamp(min=1)
            mean = h.sum(-1) / cnt
            mx = h.masked_fill(mm == 0, -1e4).amax(-1)
        return self.out(torch.cat([mean, mx], -1))


class LevelNet(nn.Module):
    """逐玩家独立编码，输出标准化的绝对分和局内相对分。"""

    def __init__(self, f_win, f_clip, f_rnd, nw, d=192, layers=4, heads=6, drop=0.1):
        super().__init__()
        self.win = SeqEnc(f_win, d, nw, 3)
        self.clip = SeqEnc(f_clip, d, nw, 4)
        self.rnd = nn.Sequential(nn.Linear(f_rnd, d), nn.GELU(), nn.Linear(d, d))
        self.typ = nn.Embedding(3, d)
        self.rid = nn.Embedding(MAXR, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, b):
        B, W = b["win_m"].shape
        C, R = b["clip_m"].shape[1], b["rnd_m"].shape[1]
        wv = self.win(b["win"].flatten(0, 1), b["win_w"].flatten(0, 1)).view(B, W, -1)
        cv = self.clip(b["clip"].flatten(0, 1), b["clip_w"].flatten(0, 1), b["clip_tm"].flatten(0, 1)).view(B, C, -1)
        rv = self.rnd(b["rnd"])
        dev = wv.device
        rr = torch.arange(R, device=dev).clamp(max=MAXR - 1).expand(B, R)
        tok = torch.cat([self.cls.expand(B, -1, -1),
                         wv + self.typ.weight[0] + self.rid(b["win_r"]),
                         cv + self.typ.weight[1] + self.rid(b["clip_r"]),
                         rv + self.typ.weight[2] + self.rid(rr)], 1)
        pad = ~torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), b["win_m"], b["clip_m"], b["rnd_m"]], 1)
        h = self.tf(tok, src_key_padding_mask=pad)
        return self.head(h[:, 0])
