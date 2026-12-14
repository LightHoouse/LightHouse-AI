"""Build a portable Colab notebook from the local Lighthouse training code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(source, kind="code"):
    row = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
    if kind == "code":
        row.update(outputs=[], execution_count=None)
    cells.append(row)


cell("""# Lighthouse v4 | Multilingual E5 dan XGBoost
Pilih runtime **CPU**, lalu **Runtime → Run all**. Notebook ini membawa salinan kode
training dari repo AI. Tidak perlu GitHub, API key, GPU atau akses Google Drive.

Data simulasi menggunakan Figma, Excel, VS Code dan PowerPoint untuk latihan.
Word dan Paint khusus pengujian. Hasilnya mengukur skenario sintetis dengan pola
pertanyaan berulang. Akurasi pengguna nyata masih perlu diuji terpisah.
""", "markdown")

cell("""import importlib.util
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

seed = 42
work = Path(tempfile.mkdtemp(prefix="lighthouse-"))
colab = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
python = sys.executable
if colab:
    subprocess.run([python, "-m", "venv", "--without-pip", str(work / "env")], check=True)
    python = str(work / "env/bin/python")
    subprocess.run([sys.executable, "-m", "pip", "--python", python, "install", "-q", "pydantic>=2,<3",
                    "numpy==2.3.5", "scikit-learn==1.8.0", "xgboost==3.1.3", "onnxruntime==1.23.2", "tokenizers==0.22.1"], check=True)

def run(*args):
    return subprocess.check_output([python, *args], cwd=work, text=True)

print(run("-V"), work)
import urllib.request, hashlib, time
base = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"
cache = work / "models/e5"
cache.mkdir(parents=True, exist_ok=True)
for name, digest in [
    ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    ("onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193")]:
    path = cache / Path(name).name
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(base + name + "?download=true", path)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    print(path.name, path.stat().st_size)
""")

cell("## 1 · Siapkan kode eksperimen\nSetiap file ditulis ke direktori sementara yang baru.", "markdown")
for name in ["lab_ai/__init__.py", "lab_ai/live.py", "lab_ai/config.py", "lab_ai/textutil.py",
             "lab_ai/llm.py", "ml/__init__.py", "ml/focus.py", "ml/features.py", "ml/inference.py",
             "ml/semantic.py", "training/multitask.py", "training/detours.py", "training/workflows.py",
             "training/__init__.py", "training/prepare_dataset.py", "training/pipeline.py"]:
    source = (ROOT / name).read_text(encoding="utf8")
    if name == "lab_ai/live.py":
        # Include only request schemas, without the production chat implementation.
        source = source[:source.index("def _safe_visible_elements")] + source[
            source.index("class Target"):source.index("def _embed_chunked")]
    assert "'''" not in source
    cell(f"""path = work / "{name}"
path.parent.mkdir(exist_ok=True)
_ = path.write_text(r'''{source}''', encoding="utf8")""")

cell("## 2 · Buat dataset dan cek pemisahan rekaman", "markdown")
cell("""print(run("-m", "training.prepare_dataset", "--seed", str(seed), "--v4"))
data = work / "datasets/synthetic-v4.jsonl"
rows = [json.loads(line) for line in data.read_text().splitlines()]
train, test = [{r["id"] for r in rows if r["split"] == split} for split in ("train", "test")]
assert train and test and not train & test
print(len(train), "rekaman latihan dan", len(test), "rekaman uji")
print(rows[0]["queries"][0])
""")

cell("## 3 · Latih XGBoost Ranker dan klasifikasi batas Task", "markdown")
cell("""metrics = json.loads(run("-m", "training.pipeline", "train", "--v4"))
print(metrics["counts"])
""")
cell("## 4 · Muat ulang dan uji kedua model\nPerhatikan hasil parafrasa secara terpisah dari pencarian nama tombol.", "markdown")
cell("""assert json.loads(run("-m", "training.pipeline", "evaluate", "--v4")) == metrics
for key in ["offline_baseline", "ranker", "v3_test", "multi_test"]:
    print(key)
    for name in ["top1", "recall5", "mrr"]:
        print(f"  {name:12} {metrics[key][name]:.3f}")
for kind, n in metrics["test_queries"].items():
    print(kind, round(n * metrics["ranker"]["top1_by_kind"][kind]), "/", n)
print("F1 berdasarkan aplikasi", round(metrics["app_switch_f1"], 3))
print("F1 segmentasi ML", round(metrics["segmentation_f1"], 3))
""")
cell("## 5 · Cek Figma → Notepad → Figma\nContoh ini berasal dari data latihan. Periksa juga bagian sesudah Login Page.", "markdown")
cell("""print(run("-c", '''
from training.pipeline import RecordedStep, json, Path
from ml.semantic import Encoder
DATA = Path("datasets/synthetic-v4.jsonl")
MODELS = Path("models/synthetic-v4")
from ml.inference import Predictor
row = json.loads(DATA.read_text().splitlines()[0])
steps = [RecordedStep.model_validate(s) for s in row["steps"]]
pred = Predictor(MODELS, Encoder()).tasks(steps, row["starts"])
for i, start in enumerate(row["starts"]):
    print(steps[start].process, steps[start].windowTitle, " | target", row["tasks"][i]+1, " | prediksi", pred[i])
'''))""")
cell("## 6 · Unduh model, laporan evaluasi dan dataset sintetis", "markdown")
cell("""bundle = work / "Lighthouse-v4.zip"
folder = work / "models/synthetic-v4"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for path in [data, folder / "ranker.json", folder / "segmentation.json", folder / "metadata.json"]:
        z.write(path, path.relative_to(work))
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    print(z.namelist())
if colab:
    from google.colab import files
    files.download(str(bundle))
else:
    print(bundle)
""")
out = ROOT / "notebooks/LightHouse.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(dict(nbformat=4, nbformat_minor=4, cells=cells,
    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"))),
    ensure_ascii=False, indent=1) + "\n", encoding="utf8")
