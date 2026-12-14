"""Download the same immutable encoder as the V4 Colab notebook."""
import hashlib
import subprocess
from pathlib import Path

from ml.semantic import FILES, REVISION


def main():
    folder = Path("models/e5")
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        remote = "onnx/" + name if name.endswith(".onnx") else name
        url = f"https://huggingface.co/Xenova/multilingual-e5-small/resolve/{REVISION}/{remote}"
        tmp = path.with_suffix(".download")
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "3", "--max-time", "300", "--output", str(tmp),
                        url + "?download=true"], check=True)
        with tmp.open("rb") as src:
            verified = hashlib.file_digest(src, "sha256").hexdigest() == digest
        if not verified:
            tmp.unlink()
            raise ValueError(f"Unexpected digest for {name}")
        tmp.replace(path)


if __name__ == "__main__":
    main()
