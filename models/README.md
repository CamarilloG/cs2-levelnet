# CS2 LevelNet v1 · Mirage checkpoints

**Noncommercial use only.** CamarilloG, 2026 · [CC BY-NC 4.0](LICENSE) · [License scope and attribution](../LICENSING.md)

All three models use 3,333,314 FP32 parameters and share the same architecture. Each directory contains the PyTorch state dictionary, its normalization statistics, the weapon vocabulary and SHA-256 checksums. Keep these files together.

| Model | Training | Download weights and metadata |
|---|---|---|
| [v1-crop40](v1-crop40/) | 8,962 matches, random round sampling | [ZIP](https://github.com/CamarilloG/cs2-levelnet/releases/download/v1.0.0/LevelNet-v1-crop40.zip) |
| [v1-full-e12](v1-full-e12/) | 8,962 matches, full rounds | [ZIP](https://github.com/CamarilloG/cs2-levelnet/releases/download/v1.0.0/LevelNet-v1-full-e12.zip) |
| [v1-5k-e12](v1-5k-e12/) | 5,000 matches, full rounds | [ZIP](https://github.com/CamarilloG/cs2-levelnet/releases/download/v1.0.0/LevelNet-v1-5k-e12.zip) |

Use [the complete release](https://github.com/CamarilloG/cs2-levelnet/releases/tag/v1.0.0) to run inference. The individual ZIPs only contain model assets and license information. Pre-match Elo is a rating target, and the evaluation covers 5E Mirage matches only. No evaluation is provided for other maps, matchmaking services or misconduct detection.

## 中文说明

预训练权重、词表和标准化参数采用 CC BY-NC 4.0，仅限非商业用途。首次运行请下载完整发布包。单模型压缩包仅提供该版本的模型资产和许可文件。
