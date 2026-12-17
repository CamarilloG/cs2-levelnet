"""在本地读取 CS2 录像或 v1 特征并输出匿名席位评分。"""

import argparse
from . import DEFAULT_MODEL, MODELS
import json
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m levelnet",
        description="从单场荒漠迷城录像估计赛前 ELO。默认向标准输出写入匿名 JSON 数组。",
    )
    parser.add_argument("input", type=Path, help="单个 .dem 或 v1 .npz 文件")
    parser.add_argument("--map", choices=["de_mirage"], dest="map_name",
                        help="仅用于确认旧版 NPZ 中缺失的地图名")
    parser.add_argument("--names", action="store_true",
                        help="附加本地录像中的昵称，仅适用于 .dem")
    parser.add_argument("--output", type=Path, help="另存为新的 .json 文件，不覆盖已有文件")
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL, help="选择权重，默认 v1-crop40")
    args = parser.parse_args(argv)
    if args.output:
        if args.output.suffix.lower() != ".json":
            parser.error("--output 必须是 .json 文件")
        if not args.output.parent.is_dir():
            parser.error("输出目录不存在")
        if args.output.exists():
            parser.error("输出文件已存在，请选择新文件")

    try:
        from .inputs import read_match
        data = read_match(args.input, map_name=args.map_name, names=args.names)
        from .predict import predict
        result = predict(*data, model_name=args.model)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                print(payload, file=out)
        else:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            print(payload)
    except ImportError as exc:
        parser.error(f"缺少依赖或无法载入 {exc.name}，请检查 requirements.txt")
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, RuntimeError, KeyError, TypeError, AttributeError, IndexError,
            OverflowError, EOFError, BadZipFile, UnpicklingError) as exc:
        parser.error(f"推理失败（{type(exc).__name__}），请检查输入、模型文件和输出路径")


if __name__ == "__main__":
    main()
