"""核对离线模型文件、权重结构及数值。运行时不访问网络。"""
import hashlib
from pathlib import Path

from levelnet import MODELS, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent / "models"


def verify(run_id=DEFAULT_MODEL):
    if run_id not in MODELS:
        raise ValueError("未知模型")
    model_dir = ROOT / run_id
    required = {"best.pt", "norm.json", "weapons.json"}
    for line in (model_dir / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split()
        if name not in required:
            raise ValueError(f"校验清单含重复或未知文件 {name}")
        required.remove(name)
        with (model_dir / name).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} 的 SHA-256 不符")
        print(f"{name}  SHA-256 一致")
    if required:
        raise ValueError(f"校验清单缺少 {sorted(required)}")

    import json
    import torch
    from levelnet.model import LevelNet

    state = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
    norm = json.loads((model_dir / "norm.json").read_text(encoding="utf8"))
    vocab = json.loads((model_dir / "weapons.json").read_text(encoding="utf8"))
    model = LevelNet(*(len(norm[k][0]) for k in ("traj", "clip", "rounds")), len(vocab))
    model.load_state_dict(state, strict=True)
    n = sum(x.numel() for x in model.parameters())
    if n != 3333314 or any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in state.values()):
        raise ValueError("权重精度、参数量或数值异常")
    print(f"LevelNet {run_id} · {n:,} 个 FP32 参数 · 全部有限")


if __name__ == "__main__":
    for version in MODELS:
        verify(version)
