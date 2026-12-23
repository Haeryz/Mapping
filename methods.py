"""只用於評估比較的其他方法：整張圖特徵（CLIP、EigenPlaces）與局部比對（SIFT、EfficientLoFTR）。網頁不需要這個檔案。"""
from core import DATA, Encoder, photo_dir, torch_device
import json
import cv2
import numpy as np
from PIL import Image, ImageOps
from rerank import LONG_SIDE, MATCHERS, ORB, inliers, to_gray

EIGENPLACES = "https://github.com/gmberton/EigenPlaces/releases/download/v1.0/ResNet50_2048_eigenplaces.pth"


class CLIP:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, CLIPVisionModelWithProjection
        name = "openai/clip-vit-base-patch16"
        self.torch, self.p = torch, AutoProcessor.from_pretrained(name)
        self.model = CLIPVisionModelWithProjection.from_pretrained(name).eval()

    def __call__(self, images):
        ims = [ImageOps.exif_transpose(i).convert("RGB").resize((224, 224), Image.BICUBIC) for i in images]   # 不裁切
        x = self.p(images=ims, return_tensors="pt", do_resize=False, do_center_crop=False)
        with self.torch.inference_mode():
            v = self.model(pixel_values=x["pixel_values"]).image_embeds
        return self.torch.nn.functional.normalize(v, dim=1).numpy().astype("float32")


class EigenPlaces:
    """專為地點辨識訓練的 ResNet50（ICCV 2023）"""
    def __init__(self):
        import torch, torchvision
        self.torch = torch
        self.backbone = torch.nn.Sequential(*list(torchvision.models.resnet50(weights=None).children())[:-2])
        s = torch.hub.load_state_dict_from_url(EIGENPLACES, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict({k[9:]: v for k, v in s.items() if k.startswith("backbone.")})
        self.backbone.eval()
        self.p, self.w, self.b = s["aggregation.1.p"], s["aggregation.3.weight"], s["aggregation.3.bias"]

    def __call__(self, images):
        F, out = self.torch.nn.functional, []
        for im in images:
            im = ImageOps.exif_transpose(im).convert("RGB")
            s = 512 / min(im.size)
            a = np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC), np.float32) / 255
            x = self.torch.from_numpy(((a - Encoder.MEAN) / Encoder.STD).transpose(2, 0, 1))[None]
            with self.torch.inference_mode():
                y = F.normalize(self.backbone(x), dim=1).clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1 / self.p)
                out.append(F.normalize(F.linear(y, self.w, self.b), dim=1)[0].numpy())
        return np.stack(out).astype("float32")


ENCODERS = {"clip": CLIP, "eigenplaces": EigenPlaces}


class SIFT(ORB):
    def __init__(self):
        self.orb = cv2.SIFT_create(2000, contrastThreshold=.01)      # 夜間照片對比低，門檻放寬
        self.bf = cv2.BFMatcher(cv2.NORM_L2)


class LoFTR:
    """EfficientLoFTR：不找特徵點，直接做密集比對。每一對都要重算，最慢。"""
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForKeypointMatching
        name = "zju-community/efficientloftr"
        self.torch, self.device = torch, torch_device()
        self.p = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForKeypointMatching.from_pretrained(name).eval().to(self.device)

    def features(self, im):
        """補黑邊成正方形，直式與橫式照片才能互相比對"""
        g = Image.fromarray(to_gray(im))
        sq = Image.new("RGB", (LONG_SIDE, LONG_SIDE))
        sq.paste(g, ((LONG_SIDE - g.width) // 2, (LONG_SIDE - g.height) // 2))
        return sq

    def match(self, a, b):
        x = self.p([[a, b]], size={"height": LONG_SIDE, "width": LONG_SIDE}, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            o = self.model(**x)
        r = self.p.post_process_keypoint_matching(o, [[(LONG_SIDE,) * 2] * 2], threshold=.2)[0]
        return inliers(r["keypoints0"].cpu().numpy(), r["keypoints1"].cpu().numpy())


ALL_MATCHERS = {**MATCHERS, "sift": SIFT, "loftr": LoFTR}


class PairCache:
    """兩張資料庫照片的吻合點數。存檔後重跑很快，新增照片時只算新的。照片換過（大小不同）會自動重算。"""
    def __init__(self, kind, db):
        self.kind, self.file, self.m, self.f = kind, DATA / "cache" / f"pairs_{kind}.json", None, {}
        self.data = json.loads(self.file.read_text("utf-8")) if self.file.exists() else {}
        self.paths = [str(p) for p in db.paths]
        self.keys = [f"{p}:{(photo_dir() / p).stat().st_size}" for p in self.paths]

    def feat(self, i):
        if i not in self.f:
            self.f[i] = self.m.features(Image.open(photo_dir() / self.paths[i]))
        return self.f[i]

    def __call__(self, a, b):
        a, b = sorted((int(a), int(b)))
        k = self.keys[a] + "|" + self.keys[b]
        if k not in self.data:
            self.m = self.m or ALL_MATCHERS[self.kind]()
            self.data[k] = self.m.match(self.feat(a), self.feat(b))
        return self.data[k]

    def save(self):
        self.file.parent.mkdir(exist_ok=True)
        self.file.write_text(json.dumps(self.data, ensure_ascii=False), "utf-8")
        self.m, self.f = None, {}
