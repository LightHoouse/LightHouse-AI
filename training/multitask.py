"""V4 challenge. All three sections share a file and reuse the same controls."""
import random

# Independent phrasings for new test recordings. No feature reads this table.
PROMPTS = {
    "Frame": (["mulai kanvas baru", "atur ukuran artboard", "buat bingkai"], "awalnya pilih bidang kerja di mana"),
    "Email": (["input alamat surel", "field e-mail", "kolom email"], "mana tempat isi alamat surat elektronik"),
    "Password": (["kotak sandi", "field password", "input kata sandi"], "bagian isian rahasia yang disembunyikan"),
    "Copy": (["gandakan tulisan notes", "nyalin teks referensi", "duplikat dari catatan"], "pindahin tulisan ke clipboard dari notepad"),
    "Paste": (["tempel hasil salinan", "masukkan isi clipboard", "paste teks"], "letakkan tulisan hasil salin di desain"),
    "Auto layout": (["susun form biar rapi", "rapikan deretan komponen", "bikin rata otomatis"], "supaya elemen tersusun teratur"),
    "Gap": (["ada ruang kosong antar isian", "jangan terlalu mepet", "jarak antara dua kotak"], "field berdempetan, renggangin gimana"),
    "Fill": (["ubah warna latar", "ganti background", "isi warna tombol"], "warnain bagian belakang dong"),
    "Export": (["simpan desain jadi gambar", "unduh png", "keluarin hasil desain"], "bisa dijadiin file gambar untuk dikirim"),
    "Button": (["buat tombol utama", "atur button", "tombol aksi"], "letak tombol konfirmasi di mana"),
}

def extra(seed=42, count=1100):
    rng = random.Random(seed + 408)
    for n in range(count):
        held = n % 5 == 4
        steps, tasks, starts, queries = [], [], [], []
        sections = rng.sample(["Login Page", "Dashboard", "Register"], 3)
        title = f"Prototype {n}"
        app = "chrome" if held else "figma"
        labels = {}
        for task, section in enumerate(sections):
            for proc, doc, actions in [
                (app, title, [section, "Frame", *rng.sample(["Email", "Password"], 2), "Minimize"]),
                ("notepad", "Reference", ["Select All", "Copy"]),
                (app, title, ["Paste", "Scroll", *rng.sample(["Fill", "Gap", "Auto layout", "Button"], 4), "Export"])
            ]:
                starts.append(len(steps))
                tasks.append(task)
                for action in actions:
                    label = action
                    event = "scroll" if action == "Scroll" else "click"
                    keys = {}
                    if action in ("Copy", "Paste") and rng.random() < .5:
                        event, label = "keypress", ""
                        keys = dict(key="C" if action == "Copy" else "V", modifiers=["Ctrl"])
                    if action in ("Frame", "Email", "Password", "Gap") and rng.random() < .5:
                        label += rng.choice([" field", " 2", " input"])
                    seq = len(steps)+1
                    labels[section, action] = f"S{seq}"
                    steps.append(dict(seq=seq, stepId=f"S{seq}", process=proc, windowTitle=doc,
                                      event=event, target=dict(name=label, controlType="Button", automationId=""), **keys))
        for action, (phrases, unseen) in PROMPTS.items():
            target = rng.choice(sections)
            subject = target.lower()
            if subject == "register":
                subject = rng.choice(["register", "daftar", "sign up"])
            if subject == "login page":
                subject = rng.choice(["login", "login page", "sign in"])
            if held:
                q = f"Di bagian {subject}, {unseen}?"
            else:
                phrase = rng.choice(phrases)
                q = rng.choice([f"Kak {phrase} di {subject} gimana?", f"{subject} mau {phrase}",
                                f"Tolong tunjukin {phrase} untuk {subject}", f"gmn {phrase} di {subject} ya"])
                if rng.random() < .2:
                    q = q.replace("tombol", "tmbl").replace("warna", "wrna").replace("jarak", "jrak")
            current = rng.choice(steps)
            queries.append(dict(question=q, currentStepId=current["stepId"], activeProcess=current["process"],
                                visibleNames=[s["target"]["name"] for s in rng.sample(steps, 3)],
                                correct=labels[target, action], kind="multi_" + action))
        yield dict(id=f"multi-{n}", split="test" if held else "train", steps=steps,
                   tasks=tasks, starts=starts, queries=queries)
