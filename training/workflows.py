"""Same-file design work with a reference, UI noise and a different task."""
import random

# Each tuple has an observable action, Indonesian training phrases and a held-out phrase.
ACTIONS = [
    ("Frame", ("mulai bikin", "buat dari awal", "mulai desain"), "pertama kali bikin"),
    ("Email", ("ubah alamat email", "input surel", "atur kolom email"), "nambahin alamat surel"),
    ("Password", ("bikin input sandi", "isi password", "atur kata sandi"), "kolom password yang tadi"),
    ("Copy", ("duplikat teks dari catatan", "salin tulisan notepad", "nyalin dari notes"), "ambil teks dari catatan"),
    ("Paste", ("tempel hasil copy", "nempelin teks", "paste dari notes"), "taruh teks yang disalin"),
    ("Auto layout", ("rapihin form", "susun sejajar", "berjejer otomatis"), "merapikan posisi field"),
    ("Gap", ("input terlalu dempet", "jarak dua field", "kasih spasi"), "kolomnya nempel banget"),
    ("Fill", ("ganti warna latar", "ubah fill", "warna background"), "ubah warna bidang"),
    ("Login button", ("bikin tombol masuk", "ubah button", "atur tombol"), "desain tombol submit"),
    ("Export", ("export hasil", "simpan ke png", "ekspor gambar"), "download hasil desain"),
]


def workflows(seed, count):
    rng = random.Random(seed + 735)
    for i in range(count):
        test = i % 5 == 4
        app = "msedge" if test else "figma"
        title = rng.choice(["UI kit", "Prototype", "Mobile app"]) + f" {i}"
        helper = "onenote" if test else rng.choice(["notes", "notepad"])
        steps, starts, tasks, ids = [], [], [], {}

        def part(task, process, doc, controls):
            starts.append(len(steps))
            tasks.append(task)
            for label in controls:
                name = label
                event = "click"
                extra = {}
                if label == "Scroll":
                    event = "scroll"
                elif label == "Switch":
                    event, name = "keypress", ""
                    extra = dict(key="Tab", modifiers=["Alt"])
                elif label in ("Copy", "Paste") and rng.random() < .5:
                    event, name = "keypress", ""
                    extra = dict(key="C" if label == "Copy" else "V", modifiers=["Ctrl"])
                elif label in ("Password", "Email", "Frame", "Gap") and rng.random() < .5:
                    name += rng.choice([" field", " 1", " input"])
                seq = len(steps) + 1
                step = dict(seq=seq, stepId=f"S{seq}", process=process, windowTitle=doc,
                            target=dict(name=name, controlType="Button", automationId=""),
                            event=event, **extra)
                steps.append(step)
                if task == 0:
                    ids[label] = step["stepId"]

        part(0, app, title, ["Login Page", "Frame", *rng.sample(["Email", "Password"], 2),
                             rng.choice(["Scroll", "Minimize", "Switch"])])
        part(0, helper, "Reference", ["Open", "Select All", "Copy", "Switch"])
        part(0, app, title, ["Paste", *rng.sample(["Fill", "Auto layout", "Gap"], 3),
                             "Login button", "Export"])
        # A different task in the same design file reuses controls from the login page.
        part(1, app, title, ["Dashboard", "Frame", "Scroll", "Fill", "Auto layout", "Gap", "Export"])
        if i % 3 == 0:
            part(1, helper, "Dashboard brief", ["Open", "Zoom"])
            part(1, app, title, ["Chart", "Save"])
        queries = []
        for label, variants, held in ACTIONS:
            phrase = held if test else rng.choice(variants)
            topic = rng.choice(["form login", "login page", "halaman masuk", "sign in"])
            question = (f"Untuk {topic}, {phrase} lewat mana ya?" if test else
                        rng.choice([f"Kak, {phrase} di {topic} gimana?", f"{topic} cara {phrase} dong",
                                    f"Boleh tunjukin {phrase} untuk {topic}?"]))
            current = rng.choice(steps)
            queries.append(dict(question=question, currentStepId=current["stepId"],
                                activeProcess=current["process"], correct=ids[label],
                                kind="same_file", visibleNames=[s["target"]["name"]
                                for s in rng.sample(steps, rng.randrange(6))]))
        yield dict(id=f"workflow-{i}", split="test" if test else "train", steps=steps,
                   starts=starts, tasks=tasks, queries=queries)
