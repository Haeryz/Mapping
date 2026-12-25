"""uv run test_api.py：檢查 API 的格式與錯誤處理（需要模型與資料庫）"""
import unittest
from fastapi.testclient import TestClient
import api
from core import DATA, photo_dir


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = TestClient(api.app)
        cls.c = cls.ctx.__enter__()
        cls.db = api.S["engine"].db

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)

    def send(self, data, **form):
        return self.c.post("/localize", files={"image": ("a.jpg", data)}, data=form)

    def test_localize(self):
        data = (photo_dir() / self.db.paths[0]).read_bytes()
        r = self.send(data).json()
        self.assertEqual((r["location_id"], r["status"], len(r["candidates"])), (self.db.nodes[0], "localized", 3))
        again = self.send(data, description="我在132門口").json()
        self.assertTrue(again["cached"])
        self.assertEqual(self.send(data, threshold=512).json()["status"], "rejected")

    def test_unknown_place(self):
        r = self.send((DATA / "unknown" / "south_elevator_1.jpg").read_bytes()).json()
        self.assertEqual((r["location_id"], r["status"]), (None, "rejected"))

    def test_bad_input(self):
        self.assertEqual(self.send(b"not an image").status_code, 422)
        self.assertEqual(self.send(b"\xff\xd8\xff\xe0" + b"0" * 50).status_code, 422)
        self.assertEqual(self.c.post("/localize").status_code, 422)
        self.assertEqual(self.send(b"0" * (api.MAX_BYTES + 1)).status_code, 413)

    def test_route(self):
        r = self.c.get("/route", params={"start": "1F_12", "destination": "1F_14"}).json()
        self.assertEqual((r["path_nodes"][0], r["path_nodes"][-1]), ("1F_12", "1F_14"))
        self.assertGreater(r["distance_estimate"], 0)
        self.assertEqual(self.c.get("/route", params={"start": "1F_12", "destination": "x"}).status_code, 404)

    def test_photo_only_from_database(self):
        self.assertEqual(self.c.get(f"/photo/{self.db.paths[0]}").headers["content-type"], "image/webp")
        for p in ("core.py", "..%2Fcore.py", "%2Fetc%2Fpasswd"):
            self.assertEqual(self.c.get(f"/photo/{p}").status_code, 404)

    def test_map(self):
        self.assertEqual(sum(n["place"] for n in self.c.get("/map").json()["nodes"]), 14)
        self.assertEqual(self.c.get("/floorplan").status_code, 200)


if __name__ == "__main__":
    unittest.main()
