# CS2 LevelNet · 从单场录像估计玩家赛前分

**CamarilloG** · [English](README.md) · [下载 v1.0.0](https://github.com/CamarilloG/cs2-levelnet/releases/tag/v1.0.0) · [PDF](https://github.com/CamarilloG/cs2-levelnet/releases/download/v1.0.0/LevelNet-v1-CamarilloG.pdf) · [研究论文](paper/LevelNet.zh-CN.md) · [引用信息](CITATION.cff)

**荒漠迷城 · 默认 v1-crop40 · 3,333,314 参数 · FP32 · 离线 CPU 推理**

用单场 CS2 录像估计每名玩家的 5E 赛前天梯分和同场相对分。无需账号、联网查询、历史战绩或已知 ELO。权重、标准化参数和类别词表随 Git 一起下载。

> 仅在荒漠迷城（`de_mirage`）优先排位上做过评估。分数是对赛前 ELO 的估计。单场结果无法判定真实长期实力、作弊或账号归属。

**使用许可**　[代码与测试 Apache-2.0](LICENSE) · [权重、词表与标准化数据 CC BY-NC 4.0](models/LICENSE) · [论文和图 CC BY 4.0](paper/LICENSE)

预训练模型仅限非商业用途。[署名和许可范围](LICENSING.md)

## 快速开始

在 Windows PowerShell 中进入仓库目录。准备 Python 3.11 与一份解压后的本地 `.dem` 录像，将示例路径替换为实际文件。首次安装依赖需要联网。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_model.py
.\.venv\Scripts\python.exe -m levelnet.example
.\.venv\Scripts\python.exe -m levelnet "D:\Demos\match.dem" --output scores.json
```

没有录像时可先运行 `python -m levelnet.example`，以两名模拟玩家检查输出格式。模拟结果仅供验证代码。

在已激活的 Python 环境中也可以直接执行以下命令。省略 `--output` 时，结果写入标准输出。为避免覆盖，指定的 JSON 文件必须为新文件。

```bash
python -m levelnet match.dem
python -m levelnet match.dem --model v1-full-e12
python -m levelnet match.dem --model v1-5k-e12
python -m levelnet match.dem --names --output local-review.json
python -m levelnet match.npz --map de_mirage
python -m unittest discover -s tests -v
```

- **录像**需为 64 tick、可解析正式回合的完整比赛文件。程序从文件头读取地图，拒绝其他地图。压缩包请在本地先解压。
- **特征文件**仅接受同一提取器约定的 v1 NPZ。旧版未记录地图，核对来源后才可使用 `--map de_mirage`。参数无法覆盖已有地图名。
- **隐私**默认只输出场内槽位，不输出 SteamID。仅在本地查看原始录像时可加 `--names` 附带昵称。个人结果请留在本机。

## 分数解读

结果为按 `pred_elo` 降序排列的 JSON 数组。每个对象对应一个槽位。

| 字段 | 含义 |
|---|---|
| `slot`、`team_first` | 从 0 开始的场内槽位及初始阵营。不能用槽位关联不同比赛 |
| `pred_elo` | 模型估计的该场赛前绝对分 |
| `pred_rel` | 独立回归的相对分，训练目标为本人赛前分减去本场有效席位的赛前均分（含本人） |
| `kills`、`deaths`、`dmg` | 提取器记录的击杀、死亡、伤害汇总 |
| `n_win`、`n_clip` | 有效轨迹窗口数与交火片段数，前者不表示胜局数 |

两个预测头独立回归。相对分不要求同场加总为零，也不等于绝对预测减去同场预测均值。

## 模型与验证

三个输入分支分别处理 8 Hz 轨迹、64 Hz 交火片段和回合汇总。卷积编码器提取局部时序特征，4 层、6 头、隐藏维度 192 的 Transformer 在单名玩家范围内聚合。默认版本训练时随机保留约 40% 至 100% 的在场回合，推理时使用整场并按窗口上限采样。

| 版本 | 测试 RMSE | 平均绝对误差 | Pearson 相关 |
|---|---:|---:|---:|
| v1-crop40（默认） | 190.6 | 148.0 | 0.890 |
| v1-full-e12（完整回合训练） | 196.4 | 151.8 | 0.884 |
| v1-5k-e12（5,000 场训练） | 204.3 | 158.2 | 0.873 |

评估使用 240 场、1,990 个有效玩家场次。训练集和测试集按对局时间划分，部分玩家重复出现。裁剪组指标来自原训练回报，仓库没有完整评估集，不能在本仓独立复算该指标。高低分段偏差、对手水平和单场波动都可能影响预测。跨地图、跨平台及定级对局未验证。

默认权重的本地回归覆盖两场 DEM 与对应 v1 特征，以及另外三场已缓存预测的特征。两项分数保留一位小数后均一致。离线测试使用合成输入，不含玩家数据。

## 文件与边界

- [推理入口](levelnet/__main__.py) · [特征提取](levelnet/features.py) · [模型](levelnet/model.py) · [预处理与预测](levelnet/predict.py)
- [默认权重校验值](models/v1-crop40/SHA256SUMS) · [离线测试](tests/test_inference.py)
- 本仓只提供推理。训练流水线、原始录像、玩家标签、数据仓库连接信息均未纳入。请仅处理有权使用的本地录像。
