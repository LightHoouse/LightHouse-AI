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


cell("""# Lighthouse | Pelatihan model di Colab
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
                    "numpy==2.3.5", "scikit-learn==1.8.0", "xgboost==3.1.3"], check=True)

def run(*args):
    return subprocess.check_output([python, *args], cwd=work, text=True)

print(run("-V"), work)
""")

cell("## 1 · Siapkan kode eksperimen\nSetiap file ditulis ke direktori sementara yang baru.", "markdown")
for name in ["lab_ai/__init__.py", "lab_ai/live.py", "lab_ai/config.py", "lab_ai/textutil.py",
             "lab_ai/llm.py", "ml/__init__.py", "ml/focus.py", "ml/features.py", "ml/inference.py",
             "training/detours.py", "training/workflows.py",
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
cell("""print(run("-m", "training.prepare_dataset", "--seed", str(seed)))
data = work / "datasets/synthetic-v3.jsonl"
rows = [json.loads(line) for line in data.read_text().splitlines()]
train, test = [{r["id"] for r in rows if r["split"] == split} for split in ("train", "test")]
assert train and test and not train & test
print(len(train), "rekaman latihan dan", len(test), "rekaman uji")
print(rows[0]["queries"][0])
""")

cell("## 3 · Latih XGBoost Ranker dan klasifikasi batas Task", "markdown")
cell("""metrics = json.loads(run("-m", "training.pipeline", "train"))
print(metrics["counts"])
""")
cell("## 4 · Muat ulang dan uji kedua model\nPerhatikan hasil parafrasa secara terpisah dari pencarian nama tombol.", "markdown")
cell("""assert json.loads(run("-m", "training.pipeline", "evaluate")) == metrics
for key in ["offline_baseline", "ranker"]:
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
from training.pipeline import DATA, MODELS, RecordedStep, json
from ml.inference import Predictor
row = json.loads(DATA.read_text().splitlines()[0])
steps = [RecordedStep.model_validate(s) for s in row["steps"]]
pred = Predictor(MODELS).tasks(steps, row["starts"])
for i, start in enumerate(row["starts"]):
    print(steps[start].process, steps[start].windowTitle, " | target", row["tasks"][i]+1, " | prediksi", pred[i])
'''))""")
cell("## 6 · Unduh model, laporan evaluasi dan dataset sintetis", "markdown")
cell("""bundle = work / "Lighthouse-ML.zip"
folder = work / "models/synthetic-v3"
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
