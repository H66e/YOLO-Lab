"""Keep the frozen pyramid prefix cached when Stage D trains the last neck block."""
from functools import lru_cache

import cv2
import torch
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor

from experiment import QUERIES
from compare_prompts import image_tensor
from model import SIZE, pyramid
from prepare import DATA, TYPES


def neck_layer(model):
    head, last = model.model[-1], model.model[-2]
    assert isinstance(head.f, list) and head.f[-1] == last.i and last.f == -1
    return last


class NeckCohort:
    def __init__(self, cohort, spec):
        self.cohort = cohort
        self.spec = spec
        self.transform = YOLOEVPSegPredictor(overrides={"verbose": False, "save": False})
        self.letterbox = LetterBox((SIZE, SIZE), auto=False)
        self.references = [ref for bank in spec["banks"] for group in bank for ref in group]
        self.query_prefix = lru_cache(maxsize=384)(self.query_prefix)
        self.reference_inputs = lru_cache(maxsize=1)(self.reference_inputs)

    @torch.no_grad()
    def prefix(self, model, image):
        captured = []
        hook = neck_layer(model).register_forward_pre_hook(lambda _, args: captured.append(args[0].cpu()))
        try:
            high, middle, _ = pyramid(model, image)
        finally:
            hook.remove()
        assert len(captured) == 1
        return high.cpu(), middle.cpu(), captured[0]

    def query_prefix(self, model, key):
        bgr = cv2.imread(str(DATA / (key + ".png")))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image).permute(2, 0, 1)[None].cuda().float() / 255
        return self.prefix(model, image)

    def reference_inputs(self, model):
        import numpy as np

        prefixes, masks = [], []
        for ref in self.references:
            bgr = cv2.imread(str(DATA / (ref["id"] + ".png")))
            x, y, w, h = ref["box"]
            label = self.transform.process_box_label(bgr, np.array([[x, y, x+w, y+h]], np.float32),
                                                     np.array([0]), self.letterbox)
            prefixes.append(self.prefix(model, image_tensor(label["img"], "cuda")))
            mask = label["visuals"].unsqueeze(0)
            assert mask.any()
            masks.append(mask)
        return prefixes, torch.cat(masks).cuda()

    @staticmethod
    def features(prefixes, model):
        a, b, c = [torch.cat(level).cuda() for level in zip(*prefixes, strict=True)]
        return [a, b, neck_layer(model)(c)]

    def features_for(self, keys, model):
        return self.features([self.query_prefix(model, key) for key in keys], model)

    def prompts(self, model):
        prefixes, masks = self.reference_inputs(model)
        head = model.model[-1]
        vectors = head.savpe(self.features(prefixes, model), masks)[:, 0]
        grouped = vectors.reshape(3, len(TYPES), 3, -1)
        return torch.stack([F.normalize(grouped[b, TYPES.index(c), :shot].mean(0), dim=0)
                            for b, shot, c in QUERIES])
