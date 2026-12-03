"""
Лабораторная работа №4. Основы нейронных сетей
Вариант 8: Weight Lifting Exercises monitored with Inertial Measurement Units (UCI)

Запуск:   python lab04_weight_lifting_nn.py [путь_к_csv]
Нужно:    pip install numpy pandas scikit-learn matplotlib ucimlrepo

Откуда берутся данные (по порядку):
  1) CSV, указанный первым аргументом, либо любой *.csv рядом со скриптом
     с "weight_lifting" / "pml-training" в имени;
  2) библиотека ucimlrepo (fetch_ucirepo(id=273));
  3) прямая ссылка на zip с archive.ics.uci.edu.
Если ничего не сработало - скачай датасет вручную со страницы
https://archive.ics.uci.edu/dataset/273 и положи CSV рядом со скриптом.

Классы: A (правильное выполнение упражнения) и B, C, D, E (четыре типичные ошибки).
Все графики и таблицы сохраняются в папку results/.
"""
import glob
import io
import os
import sys
import time
import urllib.request
import warnings
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RS = 42
OUT = "results"
os.makedirs(OUT, exist_ok=True)

ZIP_URLS = [
    "https://archive.ics.uci.edu/static/public/273/weight+lifting+exercises+monitored+with+inertial+measurement+units.zip",
    "https://archive.ics.uci.edu/static/public/273/weight%2Blifting%2Bexercises%2Bmonitored%2Bwith%2Binertial%2Bmeasurement%2Bunits.zip",
]


# ----------------------------------------------------------------------------
# 1. Загрузка
# ----------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    # 1) локальный файл
    paths = [sys.argv[1]] if len(sys.argv) > 1 else []
    for pat in ("*weight_lifting*.csv", "*pml-training*.csv", "*WearableComputing*.csv"):
        paths += [p for p in glob.glob(pat) if "Example" not in p]
    if paths and os.path.exists(paths[0]):
        print(f"Читаю локальный файл {paths[0]}")
        return pd.read_csv(paths[0], low_memory=False)

    # 2) ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo
        print("Загружаю через ucimlrepo (id=273)...")
        ds = fetch_ucirepo(id=273)
        X, y = ds.data.features, ds.data.targets
        return pd.concat([X, y], axis=1)
    except Exception as e:
        print(f"  ucimlrepo не сработал: {e}")

    # 3) zip с UCI
    for url in ZIP_URLS:
        try:
            print(f"Скачиваю {url}")
            data = urllib.request.urlopen(url, timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = [n for n in z.namelist()
                         if n.lower().endswith(".csv") and "example" not in n.lower()]
                names = names or [n for n in z.namelist() if n.lower().endswith(".csv")]
                with z.open(names[0]) as f:
                    return pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"  не вышло: {e}")

    sys.exit("Не удалось получить датасет. Скачай CSV вручную с "
             "https://archive.ics.uci.edu/dataset/273 и положи рядом со скриптом.")


def prepare(df: pd.DataFrame):
    """Оставляем только числовые датчики; сервисные колонки и пустые 'сводные' признаки убираем."""
    df.columns = [str(c).strip() for c in df.columns]
    target = next((c for c in df.columns if c.lower() in ("classe", "class")), df.columns[-1])
    service = {"user_name", "raw_timestamp_part_1", "raw_timestamp_part_2", "cvtd_timestamp",
               "new_window", "num_window", "x", "unnamed: 0", "no", "id", target.lower()}

    y = df[target].astype(str).str.strip()
    groups = df["num_window"].values if "num_window" in df.columns else None

    feats = df[[c for c in df.columns if c.lower() not in service]]
    feats = feats.apply(pd.to_numeric, errors="coerce")  # '#DIV/0!' и пустые строки -> NaN
    feats = feats.loc[:, feats.notna().mean() > 0.9]      # выкидываем сводные признаки (почти все NaN)
    feats = feats.loc[:, feats.nunique() > 1]
    # убираем строки с «мусорными» метками (повторённый заголовок, пустые значения и т.п.)
    counts = y.value_counts()
    rare = counts[counts < 10].index.tolist()
    if rare:
        print(f"Удаляю строки с редкими/некорректными метками: {rare}")
    ok = (feats.notna().all(axis=1) & ~y.isin(rare) & ~y.isin(["", "nan", "None"])).values

    X = feats[ok].reset_index(drop=True)
    y = y[ok].reset_index(drop=True)
    groups = groups[ok] if groups is not None else None
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]}, классы: {sorted(y.unique())}")
    print(y.value_counts().sort_index().to_string(), "\n")
    return X, y, groups


# ----------------------------------------------------------------------------
# 2. Разбиение train / validation / test (60 / 20 / 20) + масштабирование
# ----------------------------------------------------------------------------
def split(X, y, groups):
    idx = np.arange(len(X))
    if groups is not None:
        # соседние измерения одного окна почти одинаковы -> делим по окнам, чтобы не было утечки
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RS)
        tv, te = next(gss.split(idx, y, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RS)
        tr_i, va_i = next(gss2.split(tv, y.iloc[tv], groups[tv]))
        tr, va = tv[tr_i], tv[va_i]
        print("Разбиение по окнам измерений (num_window), утечки между выборками нет.")
    else:
        tv, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=RS)
        tr, va = train_test_split(tv, test_size=0.25, stratify=y.iloc[tv], random_state=RS)
        print("Стратифицированное случайное разбиение.")

    scaler = StandardScaler().fit(X.iloc[tr])  # масштабирование: параметры считаем ТОЛЬКО по train
    f = lambda i: scaler.transform(X.iloc[i])
    print(f"train={len(tr)}, val={len(va)}, test={len(te)}\n")
    return f(tr), f(va), f(te), y.iloc[tr].values, y.iloc[va].values, y.iloc[te].values


# ----------------------------------------------------------------------------
def fit_eval(model, Xtr, ytr, Xva, yva):
    t = time.time()
    model.fit(Xtr, ytr)
    return {"train_acc": accuracy_score(ytr, model.predict(Xtr)),
            "val_acc": accuracy_score(yva, model.predict(Xva)),
            "time_s": round(time.time() - t, 1)}


def heatmap(ax, M, xs, ys, xl, yl, title):
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
    ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
    ax.set(xlabel=xl, ylabel=yl, title=title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    plt.colorbar(im, ax=ax)


def main():
    X, y, groups = prepare(load_raw())
    Xtr, Xva, Xte, ytr, yva, yte = split(X, y, groups)
    log = []

    # ======================= PERCEPTRON =======================================
    print("=== Perceptron: learning rate (eta0) x регуляризация (alpha), penalty=l2 ===")
    etas = [0.001, 0.01, 0.1, 1.0, 10.0]
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    M = np.zeros((len(etas), len(alphas)))
    for i, e in enumerate(etas):
        for j, a in enumerate(alphas):
            m = Perceptron(eta0=e, alpha=a, penalty="l2", max_iter=1000, random_state=RS)
            r = fit_eval(m, Xtr, ytr, Xva, yva)
            M[i, j] = r["val_acc"]
            log.append({"model": "Perceptron", "exp": "eta0 x alpha",
                        "params": f"eta0={e}, alpha={a}, penalty=l2", **r})
        print(f"  eta0={e:<6}", " ".join(f"{v:.3f}" for v in M[i]))
    bi, bj = np.unravel_index(M.argmax(), M.shape)
    p_eta, p_alpha = etas[bi], alphas[bj]

    fig, ax = plt.subplots(figsize=(7, 4))
    heatmap(ax, M, alphas, etas, "alpha (регуляризация)", "eta0 (learning rate)",
            "Perceptron: accuracy на validation")
    plt.tight_layout(); plt.savefig(f"{OUT}/01_perceptron_grid.png", dpi=150); plt.close()

    print("\n=== Perceptron: тип регуляризации ===")
    pen_rows = []
    for pen in (None, "l2", "l1", "elasticnet"):
        m = Perceptron(eta0=p_eta, alpha=p_alpha, penalty=pen, max_iter=1000, random_state=RS)
        r = fit_eval(m, Xtr, ytr, Xva, yva)
        pen_rows.append((str(pen), r["train_acc"], r["val_acc"]))
        log.append({"model": "Perceptron", "exp": "penalty",
                    "params": f"eta0={p_eta}, alpha={p_alpha}, penalty={pen}", **r})
        print(f"  penalty={str(pen):11s} train={r['train_acc']:.3f}  val={r['val_acc']:.3f}")
    p_pen = max(pen_rows, key=lambda t: t[2])[0]
    p_pen = None if p_pen == "None" else p_pen

    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.38; xs = np.arange(len(pen_rows))
    ax.bar(xs - w / 2, [r[1] for r in pen_rows], w, label="train")
    ax.bar(xs + w / 2, [r[2] for r in pen_rows], w, label="validation")
    ax.set_xticks(xs, [r[0] for r in pen_rows]); ax.set(title="Perceptron: тип регуляризации", ylabel="accuracy")
    ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/02_perceptron_penalty.png", dpi=150); plt.close()

    # ======================= MLPClassifier ====================================
    print("\n=== MLP: solver x learning_rate_init (alpha=1e-4, hidden=(100,)) ===")
    lrs = [1e-4, 1e-3, 1e-2, 1e-1]
    mlp_rows, curves = [], {}

    def make(solver, lr=1e-3, alpha=1e-4, hidden=(100,)):
        return MLPClassifier(hidden_layer_sizes=hidden, solver=solver, learning_rate_init=lr,
                             alpha=alpha, max_iter=300 if solver == "lbfgs" else 100,
                             early_stopping=(solver != "lbfgs"), n_iter_no_change=8,
                             random_state=RS)

    for solver in ("sgd", "adam"):
        for lr in lrs:
            m = make(solver, lr)
            r = fit_eval(m, Xtr, ytr, Xva, yva)
            r["n_iter"] = m.n_iter_
            mlp_rows.append({"solver": solver, "lr": lr, **r})
            curves[(solver, lr)] = m.loss_curve_
            log.append({"model": "MLP", "exp": "solver x lr", "params": f"solver={solver}, lr={lr}", **r})
            print(f"  {solver:5s} lr={lr:<7} train={r['train_acc']:.3f} val={r['val_acc']:.3f} "
                  f"iter={m.n_iter_} {r['time_s']}s")
    m = make("lbfgs")
    r = fit_eval(m, Xtr, ytr, Xva, yva); r["n_iter"] = m.n_iter_
    mlp_rows.append({"solver": "lbfgs", "lr": np.nan, **r})
    log.append({"model": "MLP", "exp": "solver x lr", "params": "solver=lbfgs", **r})
    print(f"  lbfgs (lr не используется) train={r['train_acc']:.3f} val={r['val_acc']:.3f} "
          f"iter={m.n_iter_} {r['time_s']}s")

    mdf = pd.DataFrame(mlp_rows)
    best = mdf.loc[mdf["val_acc"].idxmax()]
    m_solver = best["solver"]
    m_lr = 1e-3 if np.isnan(best["lr"]) else float(best["lr"])
    print(f"-> лучший: solver={m_solver}, lr={best['lr']}, val={best['val_acc']:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for s in ("sgd", "adam"):
        d = mdf[mdf["solver"] == s]
        ax[0].plot(d["lr"], d["val_acc"], "o-", label=f"{s} (val)")
        ax[0].plot(d["lr"], d["train_acc"], "x--", label=f"{s} (train)")
    ax[0].axhline(mdf[mdf["solver"] == "lbfgs"]["val_acc"].iloc[0], color="gray", ls=":", label="lbfgs (val)")
    ax[0].set_xscale("log"); ax[0].set(xlabel="learning_rate_init", ylabel="accuracy",
                                       title="MLP: solver и learning rate"); ax[0].legend(fontsize=8)
    for (s, lr), c in curves.items():
        ax[1].plot(c, label=f"{s}, lr={lr:g}")
    ax[1].set(xlabel="эпоха", ylabel="loss", title="MLP: кривые обучения"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/03_mlp_solver_lr.png", dpi=150); plt.close()

    print("\n=== MLP: параметр регуляризации alpha ===")
    a_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    a_rows = []
    for a in a_list:
        r = fit_eval(make(m_solver, m_lr, alpha=a), Xtr, ytr, Xva, yva)
        a_rows.append({"alpha": a, **r})
        log.append({"model": "MLP", "exp": "alpha", "params": f"solver={m_solver}, lr={m_lr}, alpha={a}", **r})
        print(f"  alpha={a:<7g} train={r['train_acc']:.3f} val={r['val_acc']:.3f}")
    adf = pd.DataFrame(a_rows)
    m_alpha = float(adf.loc[adf["val_acc"].idxmax(), "alpha"])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(adf["alpha"], adf["train_acc"], "o-", label="train")
    ax.semilogx(adf["alpha"], adf["val_acc"], "s-", label="validation")
    ax.set(xlabel="alpha (L2-регуляризация)", ylabel="accuracy", title="MLP: влияние регуляризации")
    ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/04_mlp_alpha.png", dpi=150); plt.close()

    print("\n=== MLP: архитектура скрытых слоёв ===")
    archs = [(50,), (100,), (200,), (100, 50), (100, 100)]
    h_rows = []
    for h in archs:
        r = fit_eval(make(m_solver, m_lr, m_alpha, h), Xtr, ytr, Xva, yva)
        h_rows.append({"hidden": str(h), **r})
        log.append({"model": "MLP", "exp": "hidden", "params": f"hidden={h}, alpha={m_alpha}", **r})
        print(f"  hidden={str(h):10s} train={r['train_acc']:.3f} val={r['val_acc']:.3f} {r['time_s']}s")
    hdf = pd.DataFrame(h_rows)
    m_hidden = archs[int(hdf["val_acc"].idxmax())]

    # ======================= Финал: test ======================================
    print("\n=== ИТОГ: лучшие модели на тестовой выборке ===")
    final = {
        "Perceptron": Perceptron(eta0=p_eta, alpha=p_alpha, penalty=p_pen, max_iter=1000, random_state=RS),
        "MLPClassifier": make(m_solver, m_lr, m_alpha, m_hidden),
    }
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, model) in zip(axes, final.items()):
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc = accuracy_score(yte, pred)
        print(f"\n{name}: test accuracy = {acc:.4f}")
        print(classification_report(yte, pred, digits=3))
        ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}\ntest accuracy = {acc:.3f}")
        summary.append({"model": name, "test_acc": acc,
                        "val_acc": accuracy_score(yva, model.predict(Xva)),
                        "train_acc": accuracy_score(ytr, model.predict(Xtr))})
    plt.tight_layout(); plt.savefig(f"{OUT}/05_confusion_matrices.png", dpi=150); plt.close()

    sdf = pd.DataFrame(summary)
    print(sdf.round(4).to_string(index=False))
    print(f"\nПараметры Perceptron: eta0={p_eta}, alpha={p_alpha}, penalty={p_pen}")
    print(f"Параметры MLP: solver={m_solver}, lr={m_lr}, alpha={m_alpha}, hidden={m_hidden}")

    pd.DataFrame(log).to_csv(f"{OUT}/all_experiments.csv", index=False, encoding="utf-8-sig")
    sdf.to_csv(f"{OUT}/final_test_results.csv", index=False, encoding="utf-8-sig")
    print(f"\nГотово. Графики и таблицы лежат в папке '{OUT}/'.")


if __name__ == "__main__":
    main()
