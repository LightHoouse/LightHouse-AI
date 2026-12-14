"""Separate fictional design lessons with UI noise and cross-app references."""
import random


def detours(seed, count):
    rng = random.Random(seed + 91)
    for i in range(count):
        test = i % 5 == 4
        app = "chrome" if test else "figma"
        title = rng.choice(["Sign in", "Login Page", "Login"]) + f" - Project {i}"
        steps, starts, tasks, answers = [], [], [], {}

        def part(task, process, doc, controls):
            starts.append(len(steps))
            tasks.append(task)
            for name in controls:
                seq = len(steps) + 1
                step = dict(stepId=f"S{seq}", seq=seq, process=process, windowTitle=doc,
                            event="click", target=dict(name=name, automationId="", controlType="Button"))
                if name == "Scroll":
                    step["event"] = "scroll"
                if name == "Copy" and rng.random() < .35:
                    step.update(event="keypress", key="C", modifiers=["Ctrl"])
                    step["target"]["name"] = ""
                steps.append(step)
                if task == 0:
                    answers[name] = step["stepId"]

        noise = ["Scroll", "Minimize", "Maximize", "Taskbar"]
        def noisy(names):
            for _ in range(rng.randint(1, 3)):
                names.insert(rng.randrange(len(names)+1), rng.choice(noise))
            return names

        part(0, app, title, noisy(["Frame", *rng.sample(["Email", "Password"], 2)]))
        part(0, "notepad", rng.choice(["Reference", title + " notes"]), noisy(["Select All", "Copy"]))
        part(0, app, title, noisy(["Paste", "Auto layout", "Gap", "Login button"]))
        part(1, app, "Dashboard", noisy(["Frame", "Auto layout", "Gap", "Export"]))
        if i % 3 == 1:
            variants = {"Email": "Email address", "Gap": "Gap between items",
                        "Login button": "Sign in button", "Password": "Password field"}
            for step in steps:
                name = step["target"]["name"]
                step["target"]["name"] = variants.get(name, name)
        if i % 2:
            part(1, "notepad", "Dashboard notes", ["Open", "Close"])
            part(1, app, "Dashboard", ["Fill", "Export"])
        queries = []
        for name, train, held in [
            ("Frame", ["Cara bikin login page dari awal?", "mulai form masuk gimana?", "buat login page dong"], "Mau mulai desain sign in dari mana ya?"),
            ("Copy", ["Tadi nyalin teks dari catatan pakai apa?", "cara salin teks notes", "menyalin tulisan untuk login dari notepad"], "Yang disalin dari catatan login tadi lewat mana?"),
            ("Paste", ["tempel teks ke login page", "nempelin hasil ke form masuk"], "Teks ditempel ke sign in gimana?"),
            ("Email", ["kolom email di login?", "surel login di mana"], "Bagian email sign in tadi apa?"),
            ("Password", ["tadi password di login page?", "sandi form masuk di mana"], "Bikin kolom sandi buat sign in?"),
            ("Auto layout", ["rapihin form login otomatis", "biar login page sejajar", "Auto layout login"], "Gimana supaya isian sign in berjejer rapi?"),
            ("Gap", ["jarak antar input login", "spasi form masuk"], "Bagaimana bikin form login lebih renggang?"),
            ("Login button", ["mana tombol masuk form login?", "tombol login ada di mana?"], "Bagian button sign in gimana?"),
        ]:
            current = rng.choice(steps[starts[2]:starts[3]] if name == "Copy" else steps)
            queries.append(dict(question=held if test else rng.choice(train),
                                currentStepId=current["stepId"], activeProcess=current["process"],
                                visibleNames=[s["target"]["name"] for s in rng.sample(steps, 4)],
                                correct=answers[name], kind="reference" if name == "Copy" else "design"))
        yield dict(id=f"design-{i}", split="test" if test else "train", steps=steps,
                   starts=starts, tasks=tasks, queries=queries)
