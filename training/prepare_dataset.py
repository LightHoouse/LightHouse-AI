"""Create deterministic fictional recordings. No network or student data."""
import argparse
import json
import random
from pathlib import Path

from training.detours import detours
from training.workflows import workflows

DATA = Path("datasets/synthetic-v3.jsonl")
# The last two families never enter training.
FAMILIES = {
    "figma": (["Login Page", "Dashboard", "Checkout", "Profile"],
              ["Frame", "Email", "Text", "Auto layout", "Gap", "Fill", "Export"]),
    "excel": (["Penjualan", "Stok", "Anggaran", "Rekap"],
              ["Table", "Filter", "Sum", "Sort", "Format Cells", "Chart", "Save"]),
    "code": (["Navbar", "Footer", "Routing", "Sidebar"],
             ["New File", "Explorer", "Find", "Replace", "Format Document", "Run", "Terminal"]),
    "powerpnt": (["Proposal", "Demo", "Roadmap", "Evaluasi"],
                 ["New Slide", "Layout", "Text Box", "Picture", "Design", "Transitions", "Slide Show"]),
    "word": (["Laporan", "Abstrak", "Daftar isi", "Lampiran"],
             ["Heading", "Font", "Margins", "Insert", "Page Break", "References", "Print"]),
    "paint": (["Poster", "Logo", "Ikon", "Sketsa"],
              ["Brushes", "Shapes", "Rectangle", "Color", "Resize", "Crop", "Save As"]),
}
HOLDOUT = {"word", "paint"}
PROMPTS = ["Kak, {name} ada di mana?", "Tunjukin cara pakai {name} di {doc}",
           "Where is {name}?", "Gimana pakai {name}?", "Cara buka {name} dong"]
AGAIN = ["Tadi {name} di mana ya?", "Show {name} again", "Ulangi bagian {name}"]
NEXT = ["Terus ngapain?", "Langkah berikutnya apa?", "What's next?"]
PARAPHRASES = {
    "Copy": "Cara menyalin tulisan tadi gimana?",
    "Paste": "Gimana nempelin hasil salinan di sini?",
    "Auto layout": "Biar kotaknya otomatis rapi gimana?",
    "Sort": "Urutin data dari kecil ke besar dong",
    "Crop": "Gimana memotong gambar?",
    "Margins": "Jarak tepi kertas diatur di mana?",
    "Find": "Mau cari bagian kode yang tadi",
    "New Slide": "Tambah halaman presentasi gimana?",
}


def recording(app, index, rng):
    docs, controls = FAMILIES[app]
    steps, starts, tasks, queries = [], [], [], []

    def part(task, process, title, names):
        starts.append(len(steps))
        tasks.append(task)
        for name in names:
            seq = len(steps) + 1
            steps.append(dict(stepId=f"S{seq}", seq=seq, process=process, windowTitle=title,
                              event="click", target=dict(name=name, automationId="", controlType="Button")))

    first, second, third = rng.sample(docs, 3)
    if app == "figma" and index == 0:
        first, second, third = "Login Page", "Dashboard", "Profile"
    for task, doc in enumerate([first, second, third]):
        # Some tasks share a file. A reference can also have an unrelated title.
        title = first if task == 1 and rng.random() < .35 else doc
        tools = rng.sample(controls, len(controls))
        if app == "figma" and index == task == 0:
            tools = controls
        cut = rng.randint(2, 4)
        if task and rng.random() < .35:
            part(task, "chrome", title + " brief", ["Search", "Open"])
        part(task, app, title, tools[:cut])
        if task == 0 or rng.random() < .65:
            helper = "notepad" if task == 0 else rng.choice(["notepad", "chrome"])
            ref = title + " notes" if rng.random() < .5 else "Reference"
            copy = task == 0 or rng.random() < .6
            part(task, helper, ref, ["Select All", "Copy"] if copy else ["Open", "Zoom"])
            part(task, app, title, ["Paste", *tools[cut:]] if copy else tools[cut:])
        else:
            part(task, app, title + " details", tools[cut:])

    for i, start in enumerate(starts):
        stop = starts[i+1] if i+1 < len(starts) else len(steps)
        current = rng.randrange(start, min(stop, len(steps) - 1))
        active = steps[current]
        mode = rng.choice(["lookup", "lookup", "next", "repeat"])
        if mode == "next":
            target = current + 1
            question = rng.choice(NEXT)
        elif mode == "repeat" and start:
            target = rng.randrange(start)
            question = rng.choice(AGAIN).format(name=steps[target]["target"]["name"])
            # A replay refers to the most recent occurrence.
            target = max(j for j in range(current) if steps[j]["target"] == steps[target]["target"])
        else:
            mode = "lookup"
            target = rng.randrange(start, stop)
            question = rng.choice(PROMPTS).format(name=steps[target]["target"]["name"],
                                                  doc=active["windowTitle"])
            name = steps[target]["target"]["name"]
            if name in PARAPHRASES and rng.random() < .6:
                mode = "paraphrase"
                question = PARAPHRASES[name]
        visible = [s["target"]["name"] for s in steps[start:stop] if rng.random() < .65]
        queries.append(dict(question=question, currentStepId=active["stepId"],
                            activeProcess=active["process"], visibleNames=visible,
                            correct=steps[target]["stepId"], kind=mode))
    return dict(id=f"{app}-{index}", split="test" if app in HOLDOUT else "train",
                steps=steps, starts=starts, tasks=tasks, queries=queries)


def generate(seed=42, count=24):
    rng = random.Random(seed)
    for app in FAMILIES:
        for index in range(count):
            yield recording(app, index, rng)
    yield from detours(seed, count * 10)
    yield from workflows(seed, count * 12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--v4", action="store_true")
    args = parser.parse_args()
    DATA.parent.mkdir(exist_ok=True)
    rows = list(generate(args.seed))
    path = DATA
    if args.v4:
        from training.multitask import extra
        rows.extend(extra(args.seed))
        path = DATA.with_name("synthetic-v4.jsonl")
    path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())
    print(path, len(rows), "recordings,", sum(len(r["queries"]) for r in rows), "queries")


if __name__ == "__main__":
    main()
