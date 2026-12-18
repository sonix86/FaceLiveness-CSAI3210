"""Windows desktop front end for the FaceLiveness course project."""

import argparse
import codecs
import multiprocessing
import os
import subprocess
import sys
import tempfile
import traceback
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from liveness import APP_VERSION, BASE_CHECKPOINT, LIVE_CHECKPOINT


MANIFEST = Path("data/manifest.csv")
CHECKPOINT = BASE_CHECKPOINT
EVALUATION = Path("runs/evaluation.json")

PRESENTATIONS = {
    "Живое лицо": "real",
    "Распечатка": "print",
    "Фото на экране": "screen",
    "Видео на экране": "replay",
}
BACKENDS = {"DirectShow (Camo)": "dshow", "Авто": "auto"}
DEVICES = {"Авто": "auto", "CPU": "cpu", "CUDA": "cuda"}
STAGE_NAMES = {
    "collect": "Сбор с камеры",
    "import_video": "Импорт видео",
    "prepare": "Подготовка выборок",
    "train": "Обучение",
    "evaluate": "Оценка",
    "demo": "Демонстрация",
}
STAGE_HELP = {
    "collect": "Проверьте изображение в Camo Studio, источник и тип подключения.",
    "import_video": "Проверьте формат, ориентацию и видимость лица в клипе.",
    "prepare": "Проверьте разметку и наличие участников с обоими классами.",
    "train": "Проверьте подключение к интернету для загрузки весов и выбранное устройство.",
    "evaluate": "Проверьте, что модель обучена на текущей разметке.",
    "demo": "Проверьте файл модели и источник камеры.",
}


def project_directory() -> Path:
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parent

    portable = Path(sys.executable).resolve().parent
    candidate = portable.parent.parent
    if (portable.parent.name.lower() == "dist"
            and (candidate / "liveness" / "train.py").is_file()
            and (candidate / "requirements.txt").is_file()):
        return candidate
    return portable


def worker_entry(module: str):
    if module == "collect":
        from liveness.collect import main
    elif module == "import_video":
        from liveness.import_video import main
    elif module == "prepare":
        from liveness.prepare import main
    elif module == "train":
        from liveness.train import main
    elif module == "evaluate":
        from liveness.evaluate import main
    elif module == "demo":
        from liveness.demo import main
    else:
        raise ValueError(f"Unknown worker: {module}")
    return main


def run_worker(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="FaceLiveness --worker")
    parser.add_argument("module", choices=STAGE_NAMES)
    parser.add_argument("--log", type=Path, required=True)
    separator = arguments.index("--") if "--" in arguments else len(arguments)
    options = parser.parse_args(arguments[:separator])
    task_arguments = arguments[separator + 1:]

    with options.log.open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            previous_args = sys.argv
            sys.argv = [f"liveness.{options.module}", *task_arguments]
            try:
                worker_entry(options.module)()
            except SystemExit as error:
                if error.code is None or isinstance(error.code, int):
                    return error.code or 0
                print(error.code, file=sys.stderr)
                return 1
            except Exception:
                traceback.print_exc()
                return 1
            finally:
                sys.argv = previous_args
    return 0


def worker_command(module: str, log: Path, arguments: list[str]) -> list[str]:
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command += [str(Path(__file__).resolve())]
    return [*command, "--worker", module, "--log", str(log), "--", *arguments]


class FaceLivenessApp:
    def __init__(self, window: tk.Tk, workspace: Path, log_directory: Path):
        self.window = window
        self.workspace = workspace
        self.log_directory = log_directory
        self.jobs = deque()
        self.process = None
        self.current_stage = ""
        self.log_stream = None
        self.log_path = None
        self.log_decoder = None
        self.action_buttons = []

        self.source = tk.StringVar(value="0")
        self.backend = tk.StringVar(value=next(iter(BACKENDS)))
        self.devices = {"CPU": "cpu"} if getattr(sys, "frozen", False) else DEVICES
        self.device = tk.StringVar(value=next(iter(self.devices)))
        self.subject = tk.StringVar()
        self.presentation = tk.StringVar(value=next(iter(PRESENTATIONS)))
        self.count = tk.StringVar(value="20")
        self.rotation = tk.StringVar(value="0")
        demo_checkpoint = LIVE_CHECKPOINT if (workspace / LIVE_CHECKPOINT).is_file() else CHECKPOINT
        self.checkpoint = tk.StringVar(value=str(demo_checkpoint))
        self.status = tk.StringVar(value="Готово к работе.")
        self.build_window()

    def build_window(self):
        self.window.title(f"FaceLiveness v{APP_VERSION}")
        self.window.minsize(660, 620)
        self.window.geometry("760x680")
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        page = ttk.Frame(self.window, padding=14)
        page.pack(fill="both", expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(4, weight=1)

        workspace = ttk.Frame(page)
        workspace.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        workspace.columnconfigure(0, weight=1)
        ttk.Label(workspace, text=f"Рабочая папка: {self.workspace}", wraplength=560).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Button(workspace, text="Открыть", command=self.open_workspace).grid(row=0, column=1)

        camera = ttk.LabelFrame(page, text="Камера и демонстрация", padding=10)
        camera.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        camera.columnconfigure(1, weight=1)
        ttk.Label(camera, text="Номер камеры или URL").grid(row=0, column=0, sticky="w")
        ttk.Entry(camera, textvariable=self.source).grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Combobox(camera, textvariable=self.backend, values=tuple(BACKENDS),
                     width=19, state="readonly").grid(row=0, column=2, sticky="ew")
        ttk.Label(camera, text="Файл модели").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(camera, textvariable=self.checkpoint).grid(
            row=1, column=1, sticky="ew", padx=8, pady=(6, 0)
        )
        ttk.Button(camera, text="Выбрать…", command=self.choose_checkpoint).grid(
            row=1, column=2, sticky="ew", pady=(6, 0)
        )
        self.button(camera, "Запустить REAL / FAKE", self.start_demo).grid(
            row=2, column=1, sticky="w", padx=8, pady=(8, 0)
        )

        collection = ttk.LabelFrame(page, text="Сбор данных", padding=10)
        collection.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        collection.columnconfigure(1, weight=1)
        ttk.Label(collection, text="Код участника").grid(row=0, column=0, sticky="w")
        ttk.Entry(collection, textvariable=self.subject).grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Combobox(collection, textvariable=self.presentation, values=tuple(PRESENTATIONS),
                     width=19, state="readonly").grid(row=0, column=2, sticky="ew")
        ttk.Label(collection, text="Кадров за сеанс / клип").grid(
            row=1, column=0, sticky="w", pady=(6, 0)
        )
        counts = ttk.Frame(collection)
        counts.grid(row=1, column=1, columnspan=2, sticky="w", padx=8, pady=(6, 0))
        ttk.Spinbox(counts, textvariable=self.count, from_=1, to=1000, width=7).pack(side="left")
        ttk.Label(counts, text="Поворот видео").pack(side="left", padx=(14, 6))
        ttk.Combobox(counts, textvariable=self.rotation, values=("0", "90", "180", "270"),
                     width=5, state="readonly").pack(side="left")
        collection_actions = ttk.Frame(collection)
        collection_actions.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.button(collection_actions, "Собрать с камеры", self.start_collection).pack(
            side="left", padx=(0, 8)
        )
        self.button(collection_actions, "Импортировать MOV / MP4…", self.start_import).pack(side="left")
        ttk.Label(collection, text="В окне сбора пробел начинает запись. Q или Esc закрывают окно камеры.").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

        training = ttk.LabelFrame(page, text="Обучение и оценка", padding=10)
        training.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(training, text="Устройство").pack(side="left")
        ttk.Combobox(training, textvariable=self.device, values=tuple(self.devices),
                     width=8, state="readonly").pack(side="left", padx=8)
        self.button(training, "Подготовить, обучить и оценить", self.start_training).pack(side="left")

        log_panel = ttk.LabelFrame(page, text="Журнал", padding=8)
        log_panel.grid(row=4, column=0, sticky="nsew")
        log_panel.columnconfigure(0, weight=1)
        log_panel.rowconfigure(0, weight=1)
        self.log_widget = tk.Text(log_panel, height=7, wrap="word", state="disabled")
        log_scroll = ttk.Scrollbar(log_panel, command=self.log_widget.yview)
        self.log_widget.configure(yscrollcommand=log_scroll.set)
        self.log_widget.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")
        ttk.Label(page, textvariable=self.status, wraplength=680).grid(
            row=5, column=0, sticky="w", pady=(8, 0)
        )

    def button(self, parent, label, action):
        button = ttk.Button(parent, text=label, command=action)
        self.action_buttons.append(button)
        return button

    def open_workspace(self):
        try:
            os.startfile(self.workspace)
        except OSError as error:
            messagebox.showerror("Рабочая папка", str(error), parent=self.window)

    def choose_checkpoint(self):
        runs = self.workspace / "runs"
        selected = filedialog.askopenfilename(
            parent=self.window, title="Выберите файл модели",
            initialdir=runs if runs.is_dir() else self.workspace,
            filetypes=[("Модель PyTorch", "*.pt"), ("Все файлы", "*")],
        )
        if selected:
            self.checkpoint.set(selected)

    def camera_arguments(self):
        source = self.source.get().strip()
        backend = BACKENDS[self.backend.get()]
        if not source:
            raise ValueError("Укажите номер камеры или URL потока.")
        if backend == "dshow" and not source.isdecimal():
            raise ValueError("Для URL потока выберите подключение «Авто».")
        return ["--source", source, "--backend", backend]

    def collection_arguments(self):
        subject = self.subject.get().strip()
        if not subject:
            raise ValueError("Введите код участника, например p01.")
        try:
            count = int(self.count.get())
        except ValueError:
            count = 0
        if count < 1:
            raise ValueError("Укажите целое положительное количество кадров.")
        return [
            "--manifest", str(MANIFEST), "--subject", subject,
            "--presentation", PRESENTATIONS[self.presentation.get()],
            "--count", str(count), "--interval", "1",
        ]

    def start_collection(self):
        try:
            arguments = [*self.camera_arguments(), *self.collection_arguments()]
        except ValueError as error:
            messagebox.showerror("Сбор с камеры", str(error), parent=self.window)
            return
        self.start_jobs(("collect", arguments))

    def start_import(self):
        try:
            arguments = self.collection_arguments()
        except ValueError as error:
            messagebox.showerror("Импорт видео", str(error), parent=self.window)
            return
        paths = filedialog.askopenfilenames(
            parent=self.window, title="Выберите ролики одного участника и типа",
            filetypes=[("Видео MOV и MP4", "*.mov *.mp4"), ("Все файлы", "*")],
        )
        if paths:
            self.start_jobs(("import_video", [*arguments, "--rotate", self.rotation.get(), "--video", *paths]))

    def start_training(self):
        if not (self.workspace / MANIFEST).is_file():
            messagebox.showerror(
                "Обучение", "Сначала соберите или импортируйте данные участников.", parent=self.window
            )
            return
        existing = (self.workspace / CHECKPOINT).is_file() or (self.workspace / EVALUATION).is_file()
        if existing and not messagebox.askyesno(
            "Обучение", "Заменить предыдущие результаты после нового обучения и оценки?",
            parent=self.window,
        ):
            return

        manifest = ["--manifest", str(MANIFEST)]
        device = ["--device", self.devices[self.device.get()]]
        self.start_jobs(
            ("prepare", manifest),
            ("train", [*manifest, *device, "--output", str(CHECKPOINT)]),
            ("evaluate", [*manifest, *device, "--checkpoint", str(CHECKPOINT), "--output", str(EVALUATION)]),
        )

    def start_demo(self):
        try:
            arguments = self.camera_arguments()
            value = self.checkpoint.get().strip()
            if not value or not (self.workspace / Path(value)).is_file():
                raise ValueError("Выберите существующую модель .pt или сначала запустите обучение.")
        except (ValueError, OSError) as error:
            messagebox.showerror("Демонстрация", str(error), parent=self.window)
            return
        self.start_jobs(("demo", [*arguments, "--checkpoint", value, "--device", self.devices[self.device.get()]]))

    def append_log(self, text):
        if not text:
            return
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", text)
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def set_busy(self, busy):
        for button in self.action_buttons:
            button.state(["disabled"] if busy else ["!disabled"])

    def start_jobs(self, *jobs):
        if self.process is not None:
            return
        self.jobs.extend(jobs)
        self.set_busy(True)
        self.start_next()

    def start_next(self):
        self.current_stage, arguments = self.jobs.popleft()
        label = STAGE_NAMES[self.current_stage]
        self.status.set(f"Выполняется: {label}.")
        self.append_log(f"\n{label}\n")
        try:
            fd, output = tempfile.mkstemp(prefix="worker-", suffix=".log", dir=self.log_directory)
            self.log_path = Path(output)
            self.log_stream = os.fdopen(fd, "rb")
            self.log_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            self.process = subprocess.Popen(
                worker_command(self.current_stage, self.log_path, arguments),
                cwd=self.workspace, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as error:
            self.append_log(f"{error}\n")
            self.clear_worker()
            self.fail("Не удалось запустить действие. Подробности в журнале.")
            return
        self.window.after(120, self.poll)

    def poll(self):
        code = self.process.poll()
        part = self.log_stream.read()
        self.append_log(self.log_decoder.decode(part, final=code is not None).replace("\r\n", "\n").replace("\r", "\n"))
        if code is None:
            self.window.after(120, self.poll)
            return

        self.clear_worker()
        if code != 0:
            label = STAGE_NAMES[self.current_stage]
            self.fail(f"{label}: код ошибки {code}. {STAGE_HELP[self.current_stage]} Подробности в журнале.")
        elif self.jobs:
            if self.current_stage == "train":
                self.checkpoint.set(str(CHECKPOINT))
            self.start_next()
        else:
            self.status.set(f"Готово. {STAGE_NAMES[self.current_stage]}.")
            self.set_busy(False)

    def clear_worker(self):
        self.process = None
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None
        if self.log_path is not None:
            self.log_path.unlink(missing_ok=True)
            self.log_path = None

    def fail(self, text):
        self.jobs.clear()
        self.status.set(text)
        self.set_busy(False)

    def close(self):
        if self.process is not None:
            label = STAGE_NAMES[self.current_stage]
            detail = "Закройте окно камеры клавишей Q или Esc." if self.current_stage in {"collect", "demo"} else "Дождитесь завершения."
            messagebox.showinfo("Действие выполняется", f"{label}. {detail}", parent=self.window)
            return
        self.window.destroy()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return run_worker(sys.argv[2:])

    with tempfile.TemporaryDirectory(prefix="FaceLiveness-") as logs:
        window = tk.Tk()
        FaceLivenessApp(window, project_directory(), Path(logs))
        window.mainloop()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
