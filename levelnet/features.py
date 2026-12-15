"""单场 CS2 录像的 v1 特征。轨迹按 8 Hz 采样，交火片段保留 64 Hz，回合按席位汇总。"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np

VERSION = "v1"
TICKRATE = 64
TRAJ_STEP = 8
CLIP_GAP = 64        # 事件间隔 ≤1 秒算同一段交火
CLIP_PRE = 48        # 段前 0.75 秒
CLIP_POST = 16       # 段后 0.25 秒
CLIP_MAX = 320       # 单段最长 5 秒
EYE, DUCK_DROP = 64.0, 18.0

PROPS = ["X", "Y", "Z", "yaw", "pitch", "velocity_X", "velocity_Y", "velocity_Z", "health", "armor_value", "has_helmet",
         "active_weapon_name", "is_alive", "team_num", "duck_amount", "is_scoped", "flash_duration", "balance",
         "current_equip_value", "is_walking", "FIRE", "is_airborne", "is_defusing", "in_bomb_zone", "accuracy_penalty",
         "approximate_spotted_by", "total_rounds_played", "is_freeze_period", "is_bomb_planted", "team_rounds_total", "game_time"]
EVENTS = ["begin_new_match", "round_freeze_end", "cs_win_panel_match", "weapon_fire", "player_hurt", "player_death",
          "player_blind", "bomb_planted", "bomb_defused"]
NADES = {"flashbang": 0, "smokegrenade": 1, "hegrenade": 2, "molotov": 3, "incgrenade": 3, "decoy": 4}

TRAJ_FEATS = ["x", "y", "z", "vx", "vy", "vz", "yaw", "pitch", "yaw_speed_max", "pitch_speed_max", "health", "armor", "helmet",
              "alive", "duck", "scoped", "walking", "airborne", "defusing", "in_bomb_zone", "flash", "accuracy_penalty",
              "fire_frac", "equip_value", "balance", "ct", "round", "t_since_live", "freeze", "bomb_planted"]
CLIP_FEATS = ["dyaw", "dpitch", "yaw", "pitch", "vx", "vy", "vz", "speed2d", "duck", "scoped", "walking", "airborne", "fire_btn",
              "accuracy_penalty", "health", "flash",
              "e1_err_yaw", "e1_err_pitch", "e1_dist", "e1_seen", "e2_err_yaw", "e2_err_pitch", "e2_dist", "e2_seen",
              "ev_fire", "ev_dmg_dealt", "ev_dmg_taken", "ev_kill", "ev_hs_kill", "ev_death"]
ROUND_FEATS = ["present", "ct", "won", "kills", "hs_kills", "deaths", "assists", "flash_assists", "dmg_dealt", "dmg_taken",
               "team_dmg", "shots", "hits", "flash_thrown", "smoke_thrown", "he_thrown", "molly_thrown", "decoy_thrown",
               "enemies_flashed", "enemy_blind_s", "team_flashed", "equip_value", "balance_buy_start", "balance_live",
               "survived", "alive_s", "distance", "first_kill", "first_death", "planted", "defused", "round_len_s"]


def validate_map(map_name):
    if not map_name:
        raise ValueError("输入缺少地图名。旧版 NPZ 请先核实地图，再指定 --map de_mirage")
    if map_name != "de_mirage":
        raise ValueError("当前权重仅支持荒漠迷城（de_mirage）")


def f16(a):
    """转半精度前把超出范围的值截断（出生点瞬移等会有极端速度），NaN 保留。"""
    a = np.asarray(a, dtype=np.float32)
    return np.clip(a, -60000, 60000).astype(np.float16)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def is_gun(w: str) -> bool:
    w = (w or "").removeprefix("weapon_")
    return bool(w) and not w.startswith(("knife", "bayonet")) and w not in NADES and w not in ("c4", "taser", "world", "inferno")


def parse_demo(path, *, names=False):
    """直接在内存中解析本场 v1 特征，返回特征、元数据与可选昵称。"""
    import pandas as pd
    from demoparser2 import DemoParser

    p = DemoParser(str(path))
    header = p.parse_header() or {}
    if not header.get("map_name"):
        raise ValueError("DEM 头缺少地图名")
    validate_map(header["map_name"])
    ev = dict(p.parse_events(EVENTS, other=["total_rounds_played"]))
    df = p.parse_ticks(PROPS)
    if df.empty:
        raise ValueError("未找到有效录像数据")
    df["steamid"] = df["steamid"].astype(str)
    t_all = int(df["tick"].max())
    bnm = ev.get("begin_new_match")
    if bnm is not None and not bnm.empty:
        start = int(bnm["tick"].max())
    else:
        # 缺少 begin_new_match 时从第一个非热身 tick 开始
        wu = p.parse_ticks(["is_warmup_period"])
        wu = wu.groupby("tick")["is_warmup_period"].max()
        live = wu.index[~wu.fillna(False).astype(bool).to_numpy()]
        if not len(live):
            raise ValueError("未找到正式开局")
        start = int(live.min())
    wp = ev.get("cs_win_panel_match")
    end = int(wp["tick"].min()) if wp is not None and not wp.empty and int(wp["tick"].min()) > start else t_all
    df = df[(df["tick"] >= start) & (df["tick"] <= end)]
    T = end - start + 1

    pres = df[df["team_num"].isin([2, 3]) & (df["steamid"] != "0")]
    # 延续初版离线解析器的席位顺序。排序键仅在内存中使用，不输出原标识或摘要。
    def slot_order(s):
        return hashlib.sha256(f"local_infer_only:{s}".encode()).digest()[:8]

    sids = sorted(pres["steamid"].unique(), key=slot_order)
    if not 2 <= len(sids) <= 14:
        raise ValueError("玩家人数超出支持范围（2 至 14 人）")
    slot = {s: i for i, s in enumerate(sids)}
    P = len(sids)

    df = df[df["steamid"].isin(slot)]
    ti = (df["tick"].to_numpy() - start).astype(np.int64)
    pi = df["steamid"].map(slot).to_numpy()

    def grid(col, fill=np.nan, dtype=np.float32):
        a = np.full((T, P), fill, dtype=dtype)
        if col in df:
            a[ti, pi] = df[col].to_numpy(dtype=dtype, na_value=fill)
        return a

    X, Y, Z = grid("X"), grid("Y"), grid("Z")
    yaw, pitch = grid("yaw"), grid("pitch")
    vx, vy, vz = grid("velocity_X"), grid("velocity_Y"), grid("velocity_Z")
    hp, armor, helmet = grid("health"), grid("armor_value"), grid("has_helmet", 0)
    alive = grid("is_alive", 0) * (np.nan_to_num(hp) > 0)
    team = grid("team_num", 0)
    duck, scoped, walking = grid("duck_amount", 0), grid("is_scoped", 0), grid("is_walking", 0)
    airborne, defusing, inzone = grid("is_airborne", 0), grid("is_defusing", 0), grid("in_bomb_zone", 0)
    flash, acc = grid("flash_duration", 0), grid("accuracy_penalty", 0)
    fire_btn = grid("FIRE", 0)
    equip, balance = grid("current_equip_value"), grid("balance")
    vocab, codes_ = pd.factorize(df["active_weapon_name"].fillna("").astype(str))
    weapon = np.full((T, P), -1, dtype=np.int16)
    weapon[ti, pi] = vocab.astype(np.int16)
    vocab = [str(v) for v in codes_]

    # 游戏级字段：每 tick 取一行
    g = df.groupby("tick").agg(trp=("total_rounds_played", "max"), frz=("is_freeze_period", "max"),
                               bomb=("is_bomb_planted", "max"), gt=("game_time", "max"))
    trp = np.full(T, -1, dtype=np.int32)
    trp[g.index.to_numpy() - start] = g["trp"].to_numpy()
    trp = np.maximum.accumulate(trp)
    frz = np.zeros(T, np.float32)
    frz[g.index.to_numpy() - start] = g["frz"].fillna(False).to_numpy(np.float32)
    bomb = np.zeros(T, np.float32)
    bomb[g.index.to_numpy() - start] = g["bomb"].fillna(False).to_numpy(np.float32)
    dt = np.diff(g["gt"].to_numpy()) / np.maximum(1, np.diff(g.index.to_numpy()))
    tick_s = float(np.median(dt[dt > 0])) if (dt > 0).any() else float("nan")

    # 敌人是否被本人看见：vis[t, 目标, 观察者]
    vis = np.zeros((T, P, P), dtype=bool)
    sp = df[["tick", "steamid", "approximate_spotted_by"]]
    for t_, s_, lst in sp.itertuples(index=False):
        if lst is not None and len(lst):
            for o in lst:
                j = slot.get(str(o))
                if j is not None:
                    vis[t_ - start, slot[s_], j] = True

    # 回合：冻结结束 = 正式开打；总回合数 +1 = 回合结束
    fe = sorted(int(t) for t in ev["round_freeze_end"]["tick"] if start <= t <= end) if "round_freeze_end" in ev else []
    rounds, seen = [], set()
    for f in fe:
        r = int(trp[f - start])
        if r < 0 or r in seen:
            continue
        seen.add(r)
        after = np.nonzero(trp[f - start:] > r)[0]
        e = f + int(after[0]) - 1 if len(after) else end
        rounds.append([r, f, e])
    if not rounds:
        raise ValueError("未找到有效回合")
    for i, rd in enumerate(rounds):
        rd.insert(1, rounds[i - 1][3] + 1 if i else start)  # [r, buy_start, live_start, end]
    R = len(rounds)
    live_of = np.full(T, np.nan, np.float32)
    rid = np.full(T, -1, np.int32)
    for i, (r, b, l, e) in enumerate(rounds):
        live_of[b - start:e - start + 1] = l
        rid[b - start:e - start + 1] = i
    tick_abs = np.arange(start, end + 1)
    t_since = (tick_abs - live_of) / TICKRATE

    # 回合胜负：回合结束后 0.5 秒两队比分的变化
    score = grid("team_rounds_total")
    winners = []
    for r, b, l, e in rounds:
        w = 0
        k0, k1 = l - start, min(T - 1, e - start + 32)
        for tn in (2, 3):
            m0, m1 = team[k0] == tn, team[k1] == tn
            if m0.any() and m1.any() and np.nanmax(score[k1][m1]) > np.nanmax(score[k0][m0]):
                w = tn
        winners.append(w)
    ct = (team == 3).astype(np.float32)

    # ① 轨迹 8 Hz
    S = T // TRAJ_STEP
    idx = np.arange(S) * TRAJ_STEP

    def blockmax(a):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(np.abs(a[:S * TRAJ_STEP]).reshape(S, TRAJ_STEP, P), axis=1)

    with np.errstate(all="ignore"):
        dyaw_full = np.vstack([np.zeros((1, P), np.float32), wrap(np.diff(yaw, axis=0))])
        dpitch_full = np.vstack([np.zeros((1, P), np.float32), np.diff(pitch, axis=0)])
        cols = [X[idx], Y[idx], Z[idx], vx[idx], vy[idx], vz[idx], yaw[idx], pitch[idx],
                blockmax(dyaw_full), blockmax(dpitch_full), hp[idx], armor[idx], helmet[idx], alive[idx], duck[idx],
                scoped[idx], walking[idx], airborne[idx], defusing[idx], inzone[idx], flash[idx], acc[idx],
                fire_btn[:S * TRAJ_STEP].reshape(S, TRAJ_STEP, P).mean(axis=1), equip[idx], balance[idx], ct[idx],
                np.broadcast_to(rid[idx, None], (S, P)), np.broadcast_to(t_since[idx, None], (S, P)),
                np.broadcast_to(frz[idx, None], (S, P)), np.broadcast_to(bomb[idx, None], (S, P))]
    traj = f16(np.stack(cols, axis=-1).transpose(1, 0, 2))                  # [P, S, F]
    traj_weapon = weapon[idx].T.copy()                                      # [P, S]

    # 事件归到席位
    def sl(col):
        return col.astype(str).map(slot)

    fire = ev.get("weapon_fire", pd.DataFrame(columns=["tick", "user_steamid", "weapon"]))
    hurt = ev.get("player_hurt", pd.DataFrame(columns=["tick", "user_steamid", "attacker_steamid", "dmg_health", "weapon"]))
    death = ev.get("player_death", pd.DataFrame(columns=["tick", "user_steamid", "attacker_steamid", "assister_steamid", "headshot", "assistedflash", "weapon"]))
    blind = ev.get("player_blind", pd.DataFrame(columns=["tick", "user_steamid", "attacker_steamid", "blind_duration"]))
    for d in (fire, hurt, death, blind):
        d.drop(d[(d["tick"] < start) | (d["tick"] > end)].index, inplace=True)
    fire = fire.assign(s=sl(fire["user_steamid"]), gun=fire["weapon"].map(is_gun))
    hurt = hurt.assign(a=sl(hurt["attacker_steamid"]), v=sl(hurt["user_steamid"]), gun=hurt["weapon"].map(is_gun))
    death = death.assign(a=sl(death["attacker_steamid"]), v=sl(death["user_steamid"]), sa=sl(death["assister_steamid"]))
    blind = blind.assign(a=sl(blind["attacker_steamid"]), v=sl(blind["user_steamid"]))

    def team_at(s_, t_):
        return team[t_ - start, int(s_)]

    # ② 交火片段 64 Hz
    flags = np.zeros((T, P, 6), np.float32)   # fire, dmg_dealt, dmg_taken, kill, hs_kill, death
    for t_, s_ in fire.loc[fire["gun"] & fire["s"].notna(), ["tick", "s"]].itertuples(index=False):
        flags[t_ - start, int(s_), 0] = 1
    for t_, a_, v_, dmg, gun in hurt[["tick", "a", "v", "dmg_health", "gun"]].itertuples(index=False):
        if pd.notna(a_) and gun and (pd.isna(v_) or team_at(a_, t_) != team_at(v_, t_)):
            flags[t_ - start, int(a_), 1] += dmg
        if pd.notna(v_):
            flags[t_ - start, int(v_), 2] += dmg
    for t_, a_, v_, hs in death[["tick", "a", "v", "headshot"]].itertuples(index=False):
        if pd.notna(a_) and (pd.isna(v_) or a_ != v_):
            flags[t_ - start, int(a_), 3] = 1
            flags[t_ - start, int(a_), 4] = float(bool(hs))
        if pd.notna(v_):
            flags[t_ - start, int(v_), 5] = 1

    eye_z = Z + EYE - DUCK_DROP * duck
    clip_rows, clip_w, clip_idx = [], [], []
    for s_ in range(P):
        anchors = np.nonzero(flags[:, s_, [0, 1, 2, 3, 5]].any(axis=1))[0]
        if not len(anchors):
            continue
        groups, cur = [], [anchors[0]]
        for a in anchors[1:]:
            if a - cur[-1] <= CLIP_GAP:
                cur.append(a)
            else:
                groups.append(cur)
                cur = [a]
        groups.append(cur)
        for gr in groups:
            lo, hi = max(0, gr[0] - CLIP_PRE), min(T - 1, gr[-1] + CLIP_POST)
            for c0 in range(lo, hi + 1, CLIP_MAX):
                c1 = min(hi, c0 + CLIP_MAX - 1)
                tt = np.arange(c0, c1 + 1)
                own_t = team[tt, s_]
                dx = X[tt] - X[tt, s_][:, None]
                dy = Y[tt] - Y[tt, s_][:, None]
                dz = eye_z[tt] - eye_z[tt, s_][:, None]
                with np.errstate(all="ignore"):
                    hor = np.hypot(dx, dy)
                    ey = wrap(np.degrees(np.arctan2(dy, dx)) - yaw[tt, s_][:, None])
                    ep = -np.degrees(np.arctan2(dz, hor)) - pitch[tt, s_][:, None]
                    dist = np.sqrt(hor ** 2 + dz ** 2)
                enemy = (team[tt] != own_t[:, None]) & np.isin(team[tt], (2, 3)) & (alive[tt] > 0)
                enemy[:, s_] = False
                ang = np.where(enemy, np.hypot(ey, ep), np.inf)
                order = np.argsort(ang, axis=1)[:, :2]
                geo = []
                for k in range(2):
                    j = order[:, k]
                    okk = np.isfinite(ang[np.arange(len(tt)), j])
                    r_ = np.arange(len(tt))
                    geo += [np.where(okk, ey[r_, j], np.nan), np.where(okk, ep[r_, j], np.nan),
                            np.where(okk, dist[r_, j], np.nan), np.where(okk, vis[tt, j, s_], 0)]
                feats = [dyaw_full[tt, s_], dpitch_full[tt, s_], yaw[tt, s_], pitch[tt, s_], vx[tt, s_], vy[tt, s_], vz[tt, s_],
                         np.hypot(vx[tt, s_], vy[tt, s_]), duck[tt, s_], scoped[tt, s_], walking[tt, s_], airborne[tt, s_],
                         fire_btn[tt, s_], acc[tt, s_], hp[tt, s_], flash[tt, s_], *geo, *flags[tt, s_].T]
                clip_rows.append(f16(np.stack(feats, axis=-1)))
                clip_w.append(weapon[tt, s_])
                clip_idx.append([s_, c0, len(tt), int(rid[c0])])

    clips = np.concatenate(clip_rows) if clip_rows else np.zeros((0, len(CLIP_FEATS)), np.float16)
    clip_weapon = np.concatenate(clip_w) if clip_w else np.zeros(0, np.int16)
    clip_index = np.asarray(clip_idx, np.int32).reshape(-1, 4)    # slot, 起始 tick（相对开局）, 长度, 回合序号

    # ③ 回合汇总
    rf = np.zeros((P, R, len(ROUND_FEATS)), np.float32)
    F = {n: i for i, n in enumerate(ROUND_FEATS)}

    def rnd(t_):
        k = t_ - start
        if k < 0 or k >= T or rid[k] < 0:
            return None
        i = int(rid[k])
        return i if t_ >= rounds[i][2] else None   # 只算开打之后

    for i, (r, b, l, e) in enumerate(rounds):
        kb, kl, ke = b - start, l - start, e - start
        present = np.isin(team[kl], (2, 3))
        rf[:, i, F["present"]] = present
        rf[:, i, F["ct"]] = team[kl] == 3
        rf[:, i, F["won"]] = (team[kl] == winners[i]) & present
        rf[:, i, F["equip_value"]] = np.nan_to_num(equip[kl])
        rf[:, i, F["balance_buy_start"]] = np.nan_to_num(balance[min(kb + 1, T - 1)])
        rf[:, i, F["balance_live"]] = np.nan_to_num(balance[kl])
        rf[:, i, F["survived"]] = alive[ke] > 0
        rf[:, i, F["alive_s"]] = alive[kl:ke + 1].sum(axis=0) / TICKRATE
        with np.errstate(all="ignore"):
            step = np.hypot(np.diff(X[kl:ke + 1], axis=0), np.diff(Y[kl:ke + 1], axis=0))
        step = np.where((alive[kl + 1:ke + 1] > 0) & (step < 50), step, 0)
        rf[:, i, F["distance"]] = np.nansum(step, axis=0)
        rf[:, i, F["round_len_s"]] = (e - l) / TICKRATE
    for t_, s_, gun, w in fire[["tick", "s", "gun", "weapon"]].itertuples(index=False):
        i = rnd(t_)
        if i is None or pd.isna(s_):
            continue
        if gun:
            rf[int(s_), i, F["shots"]] += 1
        n = NADES.get(str(w).removeprefix("weapon_"))
        if n is not None:
            rf[int(s_), i, F[["flash_thrown", "smoke_thrown", "he_thrown", "molly_thrown", "decoy_thrown"][n]]] += 1
    for t_, a_, v_, dmg, gun in hurt[["tick", "a", "v", "dmg_health", "gun"]].itertuples(index=False):
        i = rnd(t_)
        if i is None:
            continue
        if pd.notna(v_):
            rf[int(v_), i, F["dmg_taken"]] += dmg
        if pd.notna(a_) and (pd.isna(v_) or a_ != v_):
            same = pd.notna(v_) and team_at(a_, t_) == team_at(v_, t_)
            rf[int(a_), i, F["team_dmg" if same else "dmg_dealt"]] += dmg
            if gun and not same:
                rf[int(a_), i, F["hits"]] += 1
    firsts = {}
    for t_, a_, v_, sa, hs, af in death[["tick", "a", "v", "sa", "headshot", "assistedflash"]].sort_values("tick").itertuples(index=False):
        i = rnd(t_)
        if i is None:
            continue
        if pd.notna(v_):
            rf[int(v_), i, F["deaths"]] += 1
        enemy_kill = pd.notna(a_) and pd.notna(v_) and a_ != v_ and team_at(a_, t_) != team_at(v_, t_)
        if enemy_kill:
            rf[int(a_), i, F["kills"]] += 1
            rf[int(a_), i, F["hs_kills"]] += bool(hs)
        if pd.notna(sa):
            rf[int(sa), i, F["flash_assists" if af else "assists"]] += 1
        if i not in firsts and enemy_kill:
            firsts[i] = True
            rf[int(a_), i, F["first_kill"]] = 1
            rf[int(v_), i, F["first_death"]] = 1
    for t_, a_, v_, du in blind[["tick", "a", "v", "blind_duration"]].itertuples(index=False):
        i = rnd(t_)
        if i is None or pd.isna(a_) or pd.isna(v_) or a_ == v_:
            continue
        if team_at(a_, t_) != team_at(v_, t_):
            rf[int(a_), i, F["enemies_flashed"]] += 1
            rf[int(a_), i, F["enemy_blind_s"]] += float(du or 0)
        else:
            rf[int(a_), i, F["team_flashed"]] += 1
    for name, col in (("bomb_planted", "planted"), ("bomb_defused", "defused")):
        d = ev.get(name)
        if d is None:
            continue
        for t_, s_ in d[["tick", "user_steamid"]].itertuples(index=False):
            i, j = rnd(int(t_)), slot.get(str(s_))
            if i is not None and j is not None:
                rf[j, i, F[col]] = 1

    meta = dict(version=VERSION, map_name=header["map_name"], tick_s=tick_s,
                slot_team_first=[int(team[rounds[0][2] - start, k]) for k in range(P)],
                weapon_vocab=vocab, traj_feats=TRAJ_FEATS, clip_feats=CLIP_FEATS,
                round_feats=ROUND_FEATS, traj_step=TRAJ_STEP)
    arrays = dict(traj=traj, traj_weapon=traj_weapon, clips=clips, clip_weapon=clip_weapon,
                  clip_index=clip_index, rounds=rf)

    display = {}
    if names:
        pinfo = p.parse_player_info()
        if pinfo is not None and not pinfo.empty:
            for sid, name in pinfo[["steamid", "name"]].itertuples(index=False):
                if str(sid) in slot and pd.notna(name) and str(name):
                    display[slot[str(sid)]] = str(name)
        if len(display) < P:
            for sid, group in p.parse_ticks(["name"]).groupby("steamid"):
                if str(sid) in slot:
                    labels = group["name"].dropna()
                    if not labels.empty:
                        display.setdefault(slot[str(sid)], str(labels.iloc[0]))
    return arrays, meta, display
