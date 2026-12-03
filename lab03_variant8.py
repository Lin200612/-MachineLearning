from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.30
TARGET = "ViolentCrimesPerPop"
NON_PREDICTIVE = ["state", "county", "community", "communityname", "fold"]
RESULTS_DIR = Path("results_variant8")


def load_dataset():
    """Загрузка набора данных Communities and Crime из UCI."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise SystemExit(
            "Не установлен ucimlrepo. Выполните: pip install ucimlrepo"
        ) from exc

    dataset = fetch_ucirepo(id=183)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # В зависимости от версии ucimlrepo часть столбцов может
    # находиться в features, поэтому удаляем их явно.
    X = X.drop(columns=NON_PREDICTIVE, errors="ignore")

    if TARGET in X.columns:
        X = X.drop(columns=[TARGET])

    if isinstance(y, pd.DataFrame):
        if TARGET in y.columns:
            y = y[TARGET]
        else:
            y = y.iloc[:, 0]

    # Приводим все признаки к числовому виду; символы '?' станут NaN.
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    data = X.copy()
    data[TARGET] = y
    data = data.dropna(subset=[TARGET])

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype(float)

    # Исключаем признаки, полностью состоящие из пропусков.
    X = X.dropna(axis=1, how="all")

    return X, y


def manual_train_test_split(X, y, test_size=0.30, random_state=42):
    """Ручное случайное разбиение без train_test_split."""
    rng = np.random.RandomState(random_state)
    indices = rng.permutation(len(X))
    test_count = int(round(len(X) * test_size))

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return (
        X.iloc[train_idx].copy(),
        X.iloc[test_idx].copy(),
        y.iloc[train_idx].copy(),
        y.iloc[test_idx].copy(),
    )


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return mse, np.sqrt(mse), r2_score(y_true, y_pred)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("=" * 68)
    print("ЛАБОРАТОРНАЯ РАБОТА №3 — ВАРИАНТ 8")
    print("Communities and Crime")
    print("=" * 68)

    X, y = load_dataset()

    print(f"\nВсего объектов после удаления строк без целевой переменной: {len(X)}")
    print(f"Количество предиктивных признаков: {X.shape[1]}")
    print(f"Целевая переменная: {TARGET}")
    print(f"Пропусков в признаках до обработки: {int(X.isna().sum().sum())}")

    X_train, X_test, y_train, y_test = manual_train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"\nTrain: {len(X_train)} объектов")
    print(f"Test:  {len(X_test)} объектов")

    # Импутация и масштабирование обучаются только на train.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # ---------------------------------------------------------------
    # 1. Линейная регрессия
    # ---------------------------------------------------------------
    linear_model = LinearRegression()
    linear_model.fit(X_train_scaled, y_train)
    y_pred = linear_model.predict(X_test_scaled)

    mse, rmse, r2 = metrics(y_test, y_pred)

    print("\n--- 1. ЛИНЕЙНАЯ РЕГРЕССИЯ ---")
    print(f"MSE  = {mse:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"R²   = {r2:.6f}")

    plt.figure(figsize=(8, 7))
    plt.scatter(y_test, y_pred, alpha=0.65, s=22)
    limits = [
        min(float(y_test.min()), float(np.min(y_pred))),
        max(float(y_test.max()), float(np.max(y_pred))),
    ]
    plt.plot(limits, limits, "r--", linewidth=2, label="Идеальное предсказание")
    plt.xlabel("Реальное значение ViolentCrimesPerPop")
    plt.ylabel("Предсказанное значение")
    plt.title(f"Линейная регрессия: R² = {r2:.4f}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "01_linear_regression.png", dpi=160)
    plt.close()


    # 2. Полиномиальная регрессия
    # PCA снижает число исходных признаков до 6, чтобы полиномиальное
    # расширение было вычислительно выполнимым.
    n_components = min(6, X_train_scaled.shape[1], len(X_train_scaled))
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    degrees = list(range(1, 6))
    train_r2 = []
    test_r2 = []
    poly_rows = []

    print("\n--- 2. ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ ---")
    print(f"Количество компонент PCA: {n_components}")

    for degree in degrees:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train_pca)
        X_test_poly = poly.transform(X_test_pca)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)

        pred_train = model.predict(X_train_poly)
        pred_test = model.predict(X_test_poly)

        train_score = r2_score(y_train, pred_train)
        test_score = r2_score(y_test, pred_test)

        train_r2.append(train_score)
        test_r2.append(test_score)
        poly_rows.append((degree, train_score, test_score, X_train_poly.shape[1]))

        print(
            f"Степень {degree}: "
            f"признаков после расширения = {X_train_poly.shape[1]}, "
            f"Train R² = {train_score:.5f}, "
            f"Test R² = {test_score:.5f}"
        )

    plt.figure(figsize=(10, 6))
    plt.plot(degrees, train_r2, "o-", linewidth=2, label="Train R²")
    plt.plot(degrees, test_r2, "s-", linewidth=2, label="Test R²")
    plt.xlabel("Степень полинома")
    plt.ylabel("Коэффициент детерминации R²")
    plt.title("Зависимость качества от степени полинома")
    plt.xticks(degrees)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "02_polynomial_degree.png", dpi=160)
    plt.close()

    # ---------------------------------------------------------------
    # 3. Ridge-регуляризация
    # ---------------------------------------------------------------
    alphas = np.logspace(-3, 4, 35)
    ridge_train_r2 = []
    ridge_test_r2 = []

    print("\n--- 3. RIDGE-РЕГУЛЯРИЗАЦИЯ ---")

    for alpha in alphas:
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_scaled, y_train)

        pred_train = ridge.predict(X_train_scaled)
        pred_test = ridge.predict(X_test_scaled)

        ridge_train_r2.append(r2_score(y_train, pred_train))
        ridge_test_r2.append(r2_score(y_test, pred_test))

    best_index = int(np.argmax(ridge_test_r2))
    best_alpha = float(alphas[best_index])

    best_ridge = Ridge(alpha=best_alpha)
    best_ridge.fit(X_train_scaled, y_train)
    best_pred = best_ridge.predict(X_test_scaled)
    ridge_mse, ridge_rmse, ridge_r2 = metrics(y_test, best_pred)

    print(f"Лучший alpha по Test R²: {best_alpha:.6f}")
    print(f"Лучший Test R²:          {ridge_r2:.6f}")
    print(f"MSE:                     {ridge_mse:.6f}")
    print(f"RMSE:                    {ridge_rmse:.6f}")

    plt.figure(figsize=(10, 6))
    plt.semilogx(alphas, ridge_train_r2, "o-", label="Train R²")
    plt.semilogx(alphas, ridge_test_r2, "s-", label="Test R²")
    plt.axvline(
        best_alpha,
        color="gray",
        linestyle="--",
        label=f"Лучший alpha = {best_alpha:.4g}",
    )
    plt.xlabel("Коэффициент регуляризации alpha")
    plt.ylabel("Коэффициент детерминации R²")
    plt.title("Ridge: зависимость качества от alpha")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "03_ridge_alpha.png", dpi=160)
    plt.close()

    # ---------------------------------------------------------------
    # Сохранение таблиц и итогового текстового отчёта
    # ---------------------------------------------------------------
    pd.DataFrame(
        poly_rows,
        columns=["degree", "train_r2", "test_r2", "number_of_features"],
    ).to_csv(RESULTS_DIR / "polynomial_results.csv", index=False)

    pd.DataFrame(
        {
            "alpha": alphas,
            "train_r2": ridge_train_r2,
            "test_r2": ridge_test_r2,
        }
    ).to_csv(RESULTS_DIR / "ridge_results.csv", index=False)

    best_poly_idx = int(np.argmax(test_r2))

    report = [
        "Лабораторная работа №3. Линейная регрессия",
        "Вариант 8 — Communities and Crime",
        "",
        f"Количество объектов: {len(X)}",
        f"Количество признаков: {X.shape[1]}",
        f"Train: {len(X_train)}",
        f"Test: {len(X_test)}",
        f"Целевая переменная: {TARGET}",
        "",
        "Линейная регрессия:",
        f"MSE = {mse:.6f}",
        f"RMSE = {rmse:.6f}",
        f"R2 = {r2:.6f}",
        "",
        "Полиномиальная регрессия:",
        f"Лучшая степень по Test R2: {degrees[best_poly_idx]}",
        f"Лучший Test R2: {test_r2[best_poly_idx]:.6f}",
        "",
        "Ridge:",
        f"Лучший alpha по Test R2: {best_alpha:.6f}",
        f"Test R2 = {ridge_r2:.6f}",
        f"MSE = {ridge_mse:.6f}",
        f"RMSE = {ridge_rmse:.6f}",
        "",
        "Примечание: результаты получаются при запуске скрипта;",
        "разбиение train/test фиксировано random_state=42.",
    ]
    (RESULTS_DIR / "report.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n--- ГОТОВО ---")
    print(f"Графики и таблицы сохранены в папке: {RESULTS_DIR.resolve()}")
    print("Файлы:")
    print("  01_linear_regression.png")
    print("  02_polynomial_degree.png")
    print("  03_ridge_alpha.png")
    print("  polynomial_results.csv")
    print("  ridge_results.csv")
    print("  report.txt")


if __name__ == "__main__":
    main()
