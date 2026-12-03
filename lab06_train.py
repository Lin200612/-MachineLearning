"""
Лабораторная №6. Сверточные сети. Часть 1: обучение и сохранение модели.
Набор данных: CMU Face Images (UCI), классы - направление взгляда:
left / right / straight / up. Класс берётся из имени файла:
    <user>_<pose>_<expression>_<eyes>_<scale>.pgm   например  an2i_left_angry_open_4.pgm

Запуск:  python lab06_train.py [папка_с_данными]      (по умолчанию faces_4)
Нужно:   pip install keras torch pillow numpy matplotlib   (или tensorflow вместо torch)

Результат: cnn_faces.keras (модель), classes.json (имена классов), training.png (графики).
"""
import glob
import importlib.util
import json
import os
import sys

# Выбор бэкенда Keras: torch, если установлен; иначе то, что есть (tensorflow)
if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("torch"):
    os.environ["KERAS_BACKEND"] = "torch"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import keras
from keras import layers

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "faces_4"
MODEL_FILE = "cnn_faces.keras"
CLASSES_FILE = "classes.json"
CLASSES = ["left", "right", "straight", "up"]
SEED = 42
EPOCHS = 60
BATCH = 16


def load_dataset(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*_4.pgm"), recursive=True))
    if not files:  # на случай другого масштаба / другого расширения
        files = sorted(glob.glob(os.path.join(folder, "**", "*.pgm"), recursive=True))
    if not files:
        sys.exit(f"В папке '{folder}' не найдено .pgm файлов. Распакуй faces_4 из архива CMU Face Images.")

    size = None
    X, y = [], []
    for f in files:
        parts = os.path.basename(f).split("_")
        if len(parts) < 2 or parts[1] not in CLASSES:
            continue
        img = Image.open(f).convert("L")
        size = size or img.size  # (ширина, высота) первой картинки
        if img.size != size:
            img = img.resize(size)
        X.append(np.asarray(img, dtype="float32") / 255.0)
        y.append(CLASSES.index(parts[1]))
    X = np.stack(X)[..., None]  # (N, H, W, 1)
    y = np.array(y)
    print(f"Загружено изображений: {len(X)}, размер {X.shape[2]}x{X.shape[1]}")
    for i, c in enumerate(CLASSES):
        print(f"  {c:9s} {int((y == i).sum())}")
    return X, y


def stratified_split(y, test_size=0.2):
    rng = np.random.default_rng(SEED)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_te = max(1, int(round(len(idx) * test_size)))
        te += list(idx[:n_te])
        tr += list(idx[n_te:])
    return rng.permutation(tr), rng.permutation(te)


def build_model(input_shape, n_classes):
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])


def main():
    keras.utils.set_random_seed(SEED)
    X, y = load_dataset(DATA_DIR)
    tr, te = stratified_split(y)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    print(f"train={len(Xtr)}, test={len(Xte)}")

    model = build_model(X.shape[1:], len(CLASSES))
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    hist = model.fit(
        Xtr, ytr, validation_split=0.15, epochs=EPOCHS, batch_size=BATCH, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                                 restore_best_weights=True)])

    loss, acc = model.evaluate(Xte, yte, verbose=0)
    print(f"\nТочность на тестовой выборке: {acc:.4f} (loss={loss:.4f})")

    model.save(MODEL_FILE)
    with open(CLASSES_FILE, "w", encoding="utf-8") as f:
        json.dump(CLASSES, f)
    print(f"Модель сохранена: {MODEL_FILE}, классы: {CLASSES_FILE}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.history["accuracy"], label="train")
    ax[0].plot(hist.history["val_accuracy"], label="validation")
    ax[0].set(title="Точность", xlabel="эпоха"); ax[0].legend()
    ax[1].plot(hist.history["loss"], label="train")
    ax[1].plot(hist.history["val_loss"], label="validation")
    ax[1].set(title="Loss", xlabel="эпоха"); ax[1].legend()
    plt.tight_layout(); plt.savefig("training.png", dpi=150)
    print("График сохранён: training.png")


if __name__ == "__main__":
    main()
