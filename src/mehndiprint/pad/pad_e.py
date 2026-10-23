"""PAD-E: zero-shot detectors that were never trained on fingerprint PAD data.

* SigLIP2 (CPU-friendly): score = logsumexp(live-prompt logits) - logsumexp(attack-prompt logits)
* Qwen2.5-VL-7B-Instruct (Kaggle 2xT4 only, never through an API): score = P("A")
  where A = real living fingertip, B = artificial replica, read from next-token logits.

Both see the full segmented crop (black background), padded to a square.
"""

import cv2
import numpy as np
import pandas as pd

LIVE_PROMPTS = [
    "a close-up photo of a real living human fingertip",
    "a photo of the skin of a real human finger",
]
ATTACK_PROMPTS = [
    "a photo of an artificial fingertip made of silicone",
    "a photo of a fake finger replica made of clay or glue",
    "a printed photo of a fingertip on paper",
    "a photo of a fingertip mould made of play dough",
]
VLM_QUESTION = (
    "This is a cropped photo of a fingertip taken with a smartphone for fingerprint recognition. "
    "Is it a real, living human fingertip, or an artificial replica such as silicone, gelatin, glue, "
    "clay, play dough, latex or a printed photo? Answer with one letter only.\n"
    "A) real living human fingertip\nB) artificial replica"
)


def pad_square(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img_bgr, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0)


def _embedding(out):
    """transformers >= 5 returns a ModelOutput from get_*_features; older versions a tensor."""
    import torch
    if torch.is_tensor(out):
        return out
    for key in ("pooler_output", "text_embeds", "image_embeds"):
        v = getattr(out, key, None)
        if v is not None:
            return v
    return out[0]


def _load_rgb(path: str):
    from PIL import Image
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return Image.fromarray(cv2.cvtColor(pad_square(img), cv2.COLOR_BGR2RGB))


class SiglipZeroShot:
    def __init__(self, model_name: str = "google/siglip2-base-patch16-224", device: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.n_live = len(LIVE_PROMPTS)
        with torch.no_grad():
            t = self.proc(text=LIVE_PROMPTS + ATTACK_PROMPTS, padding="max_length", max_length=64,
                          return_tensors="pt").to(self.device)
            self.text = torch.nn.functional.normalize(_embedding(self.model.get_text_features(**t)), dim=-1)

    def score_paths(self, paths: list[str], batch_size: int = 16) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                ims = [_load_rgb(p) for p in paths[i:i + batch_size]]
                px = self.proc(images=ims, return_tensors="pt").to(self.device)
                v = torch.nn.functional.normalize(_embedding(self.model.get_image_features(**px)), dim=-1)
                logits = v @ self.text.T * self.model.logit_scale.exp() + self.model.logit_bias
                live = torch.logsumexp(logits[:, :self.n_live], dim=1)
                att = torch.logsumexp(logits[:, self.n_live:], dim=1)
                out.extend((live - att).cpu().numpy().tolist())
        return np.array(out)


class QwenVLZeroShot:
    """Needs a GPU with ~16 GB (Kaggle 2xT4 with device_map='auto'). Not run on the laptop."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct", dtype: str = "float16"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_name, min_pixels=224 * 224, max_pixels=448 * 448)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), device_map="auto").eval()  # T4 has no bf16
        tok = self.proc.tokenizer
        self.ids = [tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B")]

    def score_paths(self, paths: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        for p in paths:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_QUESTION}]}]
            prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = self.proc(text=[prompt], images=[_load_rgb(p)], return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[0, -1]
            pa, pb = torch.softmax(logits[self.ids].float(), dim=0).tolist()
            out.append(pa)
        return np.array(out)


def run(scorer, bona: pd.DataFrame, attacks: pd.DataFrame, system: str, variant: str = "v0"):
    a = attacks.copy()
    a["score"] = scorer.score_paths(a["path"].tolist())
    b = bona.copy()
    b["score"] = scorer.score_paths(b["path"].tolist())
    for df in (a, b):
        df["system"], df["variant"], df["seed"] = system, variant, 0
    return a, b
