"""python test_core.py：檢查地圖、路線與定位邏輯（不需要下載模型）"""
import itertools, tempfile, unittest
from pathlib import Path
import numpy as np
import networkx as nx
from core import FloorMap, PhotoDB, list_photos, photo_map

M = FloorMap()


class T(unittest.TestCase):
    def test_all_routes(self):
        for a, b in itertools.permutations([n["id"] for n in M.places], 2):
            r = M.route(a, b)
            self.assertEqual((r["path_nodes"][0], r["path_nodes"][-1]), (a, b))
            self.assertAlmostEqual(r["distance_estimate"], nx.dijkstra_path_length(M.graph, a, b), delta=.06)
            self.assertTrue(r["steps"][-1].endswith(f"抵達「{M.nodes[b]['name']}」"))

    def test_same_place(self):
        self.assertEqual(M.route("1F_03", "1F_03")["distance_estimate"], 0)

    def test_turns(self):
        s = M.route("1F_12", "1F_14")["steps"]         # 往南走，再往東 = 左轉
        self.assertEqual(len(s), 2); self.assertTrue(s[1].startswith("左轉"))
        s = M.route("1F_14", "1F_12")["steps"]         # 往西走，再往北 = 右轉
        self.assertTrue(s[1].startswith("右轉"))

    def test_locate_and_reject(self):
        db = PhotoDB(np.eye(4, dtype="float32"), ["a", "a", "b", "c"], ["day"] * 4, list("wxyz"))
        q = np.array([0, .1, .99, 0], "float32"); q /= np.linalg.norm(q)
        self.assertEqual(db.locate(q, .5)["location_id"], "b")
        low = np.full(4, .5, "float32")
        r = db.locate(low, .8)
        self.assertIsNone(r["location_id"]); self.assertEqual(r["status"], "rejected"); self.assertEqual(len(r["candidates"]), 3)

    def test_rerank(self):
        db = PhotoDB(np.eye(4, dtype="float32"), ["a", "a", "b", "c"], ["day"] * 4, list("wxyz"))
        q = np.array([0, .7, .72, 0], "float32")
        self.assertEqual(db.locate(q)["location_id"], "b")
        points = {0: 0, 1: 90, 2: 5, 3: 0}                 # 局部比對認為 a 才對
        r = db.locate(q, 50, points.get)
        self.assertEqual((r["location_id"], r["matches"], r["candidates"][0]["photo"]), ("a", 90, "x"))
        self.assertEqual(db.locate(q, 91, points.get)["status"], "rejected")

    def test_text(self):
        from language import room_numbers
        self.assertEqual(room_numbers("我在132門口，指示牌寫105-107"), {"132"})
        db = PhotoDB(np.eye(4, dtype="float32"), ["a", "a", "b", "c"], ["day"] * 4, list("wxyz"))
        q = np.array([0, .7, .72, 0], "float32")
        self.assertEqual(db.locate(q, bonus={"a": 1})["location_id"], "a")
        self.assertEqual(db.locate(q, bonus={"b": 1})["location_id"], "b")

    def test_degenerate_matches(self):
        from unittest.mock import patch
        import cv2, rerank
        with patch.object(rerank.cv2, "findFundamentalMat", side_effect=cv2.error("退化")):
            self.assertEqual(rerank.inliers(np.zeros((9, 2)), np.zeros((9, 2))), 0)

    def test_statistics(self):
        from significance import cluster_test, holm, mcnemar
        a, b = np.array([1] * 6 + [0], bool), np.array([0] * 7, bool)
        self.assertEqual(mcnemar(a, b)[:2], (6, 0)); self.assertAlmostEqual(mcnemar(a, b)[2], 2 / 64)
        np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])
        self.assertGreaterEqual(cluster_test(a[:4], b[:4], np.arange(4))[1], .05)      # 4 個位置不可能顯著

    def test_photo_folders(self):
        self.assertTrue(set(photo_map()["folders"].values()) <= {n["id"] for n in M.places})
        with tempfile.TemporaryDirectory() as t:
            for d in ("Day/pos 1", "Night/pos 13", "position_4/day"):
                (Path(t) / d).mkdir(parents=True); (Path(t) / d / "a.jpg").touch()
            (Path(t) / "Day/pos 3").mkdir(); (Path(t) / "Day/pos 3/S__85065830.jpg").touch()     # 放錯資料夾的照片
            self.assertEqual([(r["node"], r["cond"]) for r in list_photos(Path(t))],
                             [("1F_02", "day"), ("1F_04", "day"), ("1F_11", "day"), ("1F_13", "night")])


if __name__ == "__main__":
    unittest.main()
