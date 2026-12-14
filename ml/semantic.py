"""Multilingual E5 features and task routing for the offline V4 experiment."""
import hashlib
import re
from pathlib import Path

import numpy as np

from ml.features import RANK, rank_rows
from ml.focus import incidental, process, NOTES, REFERENCE, PASTE

REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
FILES = {"tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
         "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"}
FEATURES = RANK + ["e5", "relative_e5", "task_match", "reference_match"]
TOPIC = re.compile(r"\b(log[ -]?in(?: page)?|sign[ -]?in|halaman masuk|form masuk|dashboard|register|sign[ -]?up|daftar)\b", re.I)
DESCRIPTIONS = {
    "copy": "Copy Ctrl+C. Menyalin isi catatan ke clipboard. Ambil tulisan dari aplikasi referensi.",
    "paste": "Paste Ctrl+V. Masukkan teks dari clipboard ke desain. Tempelkan isi salinan.",
    "auto layout": "Auto layout. Menata dan merapikan susunan elemen form secara otomatis. Align fields.",
    "gap": "Gap. Mengatur jarak antar kolom yang terlalu dekat, mepet atau saling menempel. Spacing.",
    "fill": "Fill. Memberi warna latar belakang objek. Background color.",
    "export": "Export. Download dan unduh desain sebagai berkas gambar PNG.",
    "frame": "Frame. Membuat bidang desain baru, langkah awal membuat halaman.",
    "button": "Button. Tombol untuk mengirim formulir. Submit.",
    "email": "Email. Isian alamat surel pengguna.",
    "password": "Password. Input kata sandi rahasia.",
}


def topic(text):
    match = TOPIC.search(text)
    if not match:
        return None
    value = match[0].lower()
    if value == "dashboard":
        return value
    return "register" if re.match(r"register|sign[ -]?up|daftar", value) else "login"


def action(step):
    if "ctrl" in map(str.lower, step.modifiers):
        shortcut = {"c": "copy", "v": "paste"}.get((step.key or "").lower())
        if shortcut:
            return shortcut
    name = step.target.name.strip().lower()
    if name.endswith(" button"):
        return "button"
    return next((key for key in DESCRIPTIONS if name == key or name.startswith(key+" ")),
                name or step.key or step.event)


def route(req):
    target = topic(req.question)
    if not target:
        return [0] * len(req.steps)
    current = None
    matches = []
    for s in req.steps:
        if not incidental(s) and process(s) not in NOTES:
            marker = topic(s.target.name) if TOPIC.fullmatch(s.target.name.strip()) else None
            current = marker or topic(s.windowTitle) or current
        matches.append(int(current == target))
    return matches


def query(text):
    return "query: " + " ".join(TOPIC.sub(" ", text.lower()).split())


def passage(label):
    return "passage: " + DESCRIPTIONS.get(label, label)


class Encoder:
    def __init__(self, folder=Path("models/e5"), *, transient=False):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        for filename, expected in FILES.items():
            with (folder / filename).open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                    raise ValueError("Invalid encoder file " + filename)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=80)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        self.transient = transient
        options.intra_op_num_threads = 1 if transient else 2
        self.model = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                                          providers=["CPUExecutionProvider"])
        self.cache = {}

    def prepare(self, texts):
        missing = sorted(set(texts) - self.cache.keys())
        # Dynamic int8 quantization depends on batch contents. Match online inference.
        for text in missing:
            batch = [text]
            encoded = self.tokenizer.encode_batch(batch)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feed = {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
            values = self.model.run(None, {x.name: feed[x.name] for x in self.model.get_inputs()})[0]
            pooled = (values * mask[..., None]).sum(axis=1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
            self.cache.update(zip(batch, pooled))

    def scores(self, question, labels):
        q = query(question)
        docs = [passage(label) for label in labels]
        try:
            self.prepare([q, *docs])
            return [float(self.cache[q] @ self.cache[d]) for d in docs]
        finally:
            if self.transient:
                # The single shadow worker may retain only static control descriptions.
                self.cache = {passage(k): self.cache[passage(k)] for k in DESCRIPTIONS
                              if passage(k) in self.cache}


def features(req, encoder):
    labels = [action(s) for s in req.steps]
    scores = encoder.scores(req.question, labels)
    matches = route(req)
    wants_notes = bool(REFERENCE.search(req.question) and not PASTE.search(req.question))
    eligible = [bool(m and not incidental(s) and (wants_notes or process(s) not in NOTES))
                for m, s in zip(matches, req.steps)]
    best = max((v for v, use in zip(scores, eligible) if use), default=max(scores))
    routed = any(eligible)
    for i, base in enumerate(rank_rows(req)):
        if routed:
            base[RANK.index("in_scope")] = int(eligible[i])
        yield base + [scores[i], scores[i]-best, matches[i],
                      int(wants_notes and process(req.steps[i]) in NOTES)]
