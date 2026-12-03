"""
Лабораторная №6. Часть 2: загрузка модели из файла и проверка классификатора.

Запуск:
  python lab06_check.py                      - откроется окно выбора файлов (или ввод пути в консоли)
  python lab06_check.py путь1 путь2 папка    - файлы и/или папки с изображениями

Если в имени файла есть метка (формат CMU: user_pose_expression_eyes_scale.pgm),
считается точность по всем проверенным файлам.
"""
import glob
import importlib.util
import json
import os
import sys

if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("torch"):
    os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
from PIL import Image
import keras

MODEL_FILE = "cnn_faces.keras"
CLASSES_FILE = "classes.json"
EXT = (".pgm", ".png", ".jpg", ".jpeg", ".bmp")


def pick_paths():
    if len(sys.argv) > 1:
        return sys.argv[1:]
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        paths = filedialog.askopenfilenames(title="Выберите изображения",
                                            filetypes=[("Изображения", "*.pgm *.png *.jpg *.jpeg *.bmp")])
        root.destroy()
        if paths:
            return list(paths)
    except Exception:
        pass
    raw = input("Путь к файлу или папке с изображениями: ").strip().strip('"')
    return [raw] if raw else []


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for e in EXT:
                files += glob.glob(os.path.join(p, "**", f"*{e}"), recursive=True)
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"Не найдено: {p}")
    return sorted(set(files))


def main():
    if not os.path.exists(MODEL_FILE):
        sys.exit(f"Нет файла модели {MODEL_FILE}. Сначала запусти lab06_train.py.")
    model = keras.saving.load_model(MODEL_FILE)
    classes = json.load(open(CLASSES_FILE, encoding="utf-8"))
    _, h, w, _ = model.input_shape

    files = collect(pick_paths())
    if not files:
        sys.exit("Файлы не выбраны.")

    X = np.stack([np.asarray(Image.open(f).convert("L").resize((w, h)), dtype="float32") / 255.0
                  for f in files])[..., None]
    probs = model.predict(X, verbose=0)
    pred = probs.argmax(axis=1)

    correct = total = 0
    for f, p, pr in zip(files, pred, probs):
        parts = os.path.basename(f).split("_")
        true = parts[1] if len(parts) > 1 and parts[1] in classes else None
        line = f"{os.path.basename(f):38s} -> {classes[p]:9s} ({pr[p]:.0%})"
        if true:
            total += 1
            correct += int(classes[p] == true)
            line += f"   истина: {true:9s} {'OK' if classes[p] == true else 'ОШИБКА'}"
        print(line)

    if total:
        print(f"\nТочность: {correct}/{total} = {correct / total:.2%}")


if __name__ == "__main__":
    main()
