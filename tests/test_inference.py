"""运行 python -m unittest discover -s tests。"""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from levelnet.__main__ import main
from levelnet.features import CLIP_FEATS, ROUND_FEATS, TRAJ_FEATS
from levelnet.inputs import read_match
from levelnet.predict import predict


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


class LevelNetTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "match.npz"
        self.arrays, self.meta = synthetic_match()

    def save(self):
        meta = np.frombuffer(json.dumps(self.meta).encode(), dtype=np.uint8)
        np.savez_compressed(self.path, meta=meta, **self.arrays)
        return self.path

    def test_inference_output(self):
        out = self.path.with_suffix(".json")
        main([str(self.save()), "--output", str(out)])
        rows = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual({r["slot"] for r in rows}, {0, 1})
        self.assertGreaterEqual(rows[0]["pred_elo"], rows[1]["pred_elo"])
        # 固定权重与合成输入的回归值，只检查数值路径。允许 CPU 浮点舍入差异。
        np.testing.assert_allclose(
            [[r["pred_elo"], r["pred_rel"]] for r in rows],
            [[2353.4, 64.2], [2035.4, 44.2]], rtol=0, atol=0.2,
        )
        for row in rows:
            self.assertEqual(set(row), {
                "slot", "team_first", "pred_elo", "pred_rel", "kills", "deaths",
                "dmg", "n_win", "n_clip",
            })
            self.assertTrue(np.isfinite([row["pred_elo"], row["pred_rel"]]).all())
        self.assertEqual(sorted((r["n_clip"], r["n_win"]) for r in rows), [(0, 1), (1, 2)])

    def test_other_slot_and_display_do_not_change_score(self):
        arrays, meta, display = read_match(self.save())
        self.assertNotIn("sigs", meta)
        original = {r["slot"]: r for r in predict(arrays, meta, display)}
        arrays["rounds"][1, 0, 3] = 5
        other = {r["slot"]: r for r in predict(arrays, meta, {0: "匿名甲"})}
        self.assertEqual(other[0].pop("name"), "匿名甲")
        self.assertEqual(original[0], other[0])

    def test_legacy_map(self):
        del self.meta["map_name"]
        with self.assertRaisesRegex(ValueError, "--map"):
            read_match(self.save())
        self.assertEqual(len(read_match(self.path, map_name="de_mirage")[0]["traj"]), 2)

    def test_wrong_map_cannot_be_overridden(self):
        self.meta["map_name"] = "de_dust2"
        with self.assertRaisesRegex(ValueError, "de_mirage"):
            read_match(self.save(), map_name="de_mirage")

    def test_dem_map_checked_before_extraction(self):
        dem = self.path.with_suffix(".dem")
        dem.touch()
        with patch("demoparser2.DemoParser") as parser:
            parser.return_value.parse_header.return_value = {"map_name": "de_nuke"}
            with self.assertRaisesRegex(ValueError, "de_mirage"):
                read_match(dem)
            parser.return_value.parse_ticks.assert_not_called()

    def test_bad_clip_length(self):
        self.arrays["clip_index"][0, 2] = 321
        with self.assertRaisesRegex(ValueError, "片段"):
            read_match(self.save())

    def test_wrong_order(self):
        self.meta["traj_feats"] = TRAJ_FEATS[::-1]
        with self.assertRaisesRegex(ValueError, "特征"):
            read_match(self.save())

    def test_names_require_raw_demo(self):
        with self.assertRaisesRegex(ValueError, "--names"):
            read_match(self.save(), names=True)

    def test_existing_file_preserved(self):
        out = self.path.with_suffix(".json")
        out.write_text("原始内容", encoding="utf-8")
        with self.assertRaises(SystemExit) as err, redirect_stderr(io.StringIO()):
            main([str(self.save()), "--output", str(out)])
        self.assertEqual(err.exception.code, 2)
        self.assertEqual(out.read_text(encoding="utf-8"), "原始内容")


if __name__ == "__main__":
    unittest.main()
