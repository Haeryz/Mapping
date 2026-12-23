"""文字描述 → 每個位置的分數。門牌號碼直接比對，其餘用多語句向量比對 data/landmarks.json。"""
import json, re
from core import DATA
import numpy as np

MODEL = "intfloat/multilingual-e5-small"
TEMP = 0.02


def room_numbers(text):
    """門牌號碼；「105-107」這種指示牌上的範圍不算"""
    text = re.sub(r"\d+\s*[-–~～到至]\s*\d+", " ", text)
    return set(re.findall(r"(?<!\d)1\d\d(?!\d)", text))


class TextLocator:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok, self.model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
        self.places = {k: v for k, v in json.loads((DATA / "landmarks.json").read_text("utf-8")).items() if k != "說明"}
        self.ref = self.embed(["passage: " + v["text"] for v in self.places.values()])

    def embed(self, texts):
        x = self.tok(texts, padding=True, truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            h, m = self.model(**x).last_hidden_state, x["attention_mask"][..., None]
        return self.torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy()

    def __call__(self, text):
        """回傳 {位置: 分數}。語意相似度經 softmax（合計為 1），門牌相符再加 1。"""
        s = self.ref @ self.embed(["query: " + text])[0]
        p = np.exp((s - s.max()) / TEMP)
        p, rooms = p / p.sum(), room_numbers(text)
        return {k: float(p[i]) + bool(rooms & set(v["rooms"])) for i, (k, v) in enumerate(self.places.items())}
