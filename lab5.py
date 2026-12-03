    """
    Лабораторная работа №5. Алгоритмы кластеризации данных
    Вариант 8: SMS Spam Collection (UCI Machine Learning Repository)
    
    Запуск:  python lab05_sms_clustering.py
    Нужно:   pip install numpy pandas scikit-learn matplotlib
    
    Датасет скачивается автоматически. Если нет интернета - скачай вручную
    https://archive.ics.uci.edu/dataset/228/sms+spam+collection
    и положи файл SMSSpamCollection (без расширения) рядом со скриптом.
    
    Все графики и таблицы сохраняются в папку results/.
    """
    import io
    import os
    import urllib.request
    import warnings
    import zipfile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.manifold import TSNE
    from sklearn.metrics import (adjusted_rand_score, homogeneity_score,
                                 normalized_mutual_info_score, silhouette_score,
                                 v_measure_score)
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore")
    RANDOM_STATE = 42
    OUT = "results"
    os.makedirs(OUT, exist_ok=True)

    URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    LOCAL = "SMSSpamCollection"


    # ----------------------------------------------------------------------------
    # 1. Загрузка данных
    # ----------------------------------------------------------------------------
    def load_data() -> pd.DataFrame:
        if os.path.exists(LOCAL):
            raw = open(LOCAL, encoding="utf-8").read()
        else:
            print("Скачиваю датасет с UCI...")
            data = urllib.request.urlopen(URL, timeout=60).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                raw = z.read("SMSSpamCollection").decode("utf-8")
            with open(LOCAL, "w", encoding="utf-8") as f:
                f.write(raw)
        rows = [line.split("\t", 1) for line in raw.splitlines() if "\t" in line]
        return pd.DataFrame(rows, columns=["label", "text"])


    # ----------------------------------------------------------------------------
    # 2. Признаки + масштабирование (scaling)
    # ----------------------------------------------------------------------------
    def build_features(df: pd.DataFrame):
        """TF-IDF -> LSA (SVD) + числовые признаки -> StandardScaler."""
        text = df["text"]

        tfidf = TfidfVectorizer(stop_words="english", min_df=2, max_features=5000,
                                sublinear_tf=True)
        X_tfidf = tfidf.fit_transform(text)
        X_lsa = TruncatedSVD(n_components=min(100, X_tfidf.shape[1] - 1), random_state=RANDOM_STATE
                             ).fit_transform(X_tfidf)

        num = pd.DataFrame({
            "len_chars": np.log1p(text.str.len()),
            "n_words": np.log1p(text.str.split().str.len()),
            "n_digits": np.log1p(text.str.count(r"\d")),
            "upper_ratio": text.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1)),
            "n_special": np.log1p(text.str.count(r"[^\w\s]")),
            "has_url": text.str.contains(r"http|www\.|\.com|\.co\.uk", case=False).astype(int),
        })

        X_raw = np.hstack([X_lsa, num.values])
        X = StandardScaler().fit_transform(X_raw)  # масштабирование признаков
        print(f"Матрица признаков: {X.shape} (100 LSA + {num.shape[1]} числовых), "
              f"mean≈{X.mean():.2f}, std≈{X.std():.2f}")
        return X, X_tfidf, tfidf


    # ----------------------------------------------------------------------------
    # Метрики
    # ----------------------------------------------------------------------------
    def evaluate(X, labels, y_true):
        mask = labels != -1  # шум DBSCAN в метриках не учитываем
        n_clusters = len(set(labels[mask]))
        res = {"n_clusters": n_clusters, "noise_%": round(100 * (~mask).mean(), 1)}
        if n_clusters >= 2 and mask.sum() > n_clusters:
            res["silhouette"] = silhouette_score(X[mask], labels[mask])
        else:
            res["silhouette"] = np.nan
        res["ARI"] = adjusted_rand_score(y_true, labels)
        res["NMI"] = normalized_mutual_info_score(y_true, labels)
        res["homogeneity"] = homogeneity_score(y_true, labels)
        res["V-measure"] = v_measure_score(y_true, labels)
        return res


    def run_grid(name, X, y_true, configs, fit_fn):
        rows, all_labels = [], {}
        for params in configs:
            labels = fit_fn(X, **params)
            key = str(params)
            all_labels[key] = labels
            rows.append({"algorithm": name, "params": key, **evaluate(X, labels, y_true)})
            print(f"  {name:14s} {key:55s} sil={rows[-1]['silhouette']:.3f}  "
                  f"ARI={rows[-1]['ARI']:.3f}  clusters={rows[-1]['n_clusters']}")
        return pd.DataFrame(rows), all_labels


    # ----------------------------------------------------------------------------
    # Алгоритмы
    # ----------------------------------------------------------------------------
    def fit_kmeans(X, k):
        return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)


    def fit_agglo(X, k, linkage):
        return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)


    def fit_dbscan(X, eps, min_samples):
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


    # ----------------------------------------------------------------------------
    def main():
        df = load_data()
        y_true = (df["label"] == "spam").astype(int).values
        print(f"Сообщений: {len(df)}, spam: {y_true.sum()} ({100*y_true.mean():.1f}%)\n")

        X, X_tfidf, tfidf = build_features(df)
        ks = range(2, 11)
        results = []

        # --- Эксперимент 1: K-Means --------------------------------------------
        print("\n== K-Means ==")
        km_df, km_labels = run_grid("KMeans", X, y_true, [{"k": k} for k in ks], fit_kmeans)
        km_df["inertia"] = [KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X).inertia_
                            for k in ks]
        results.append(km_df)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(list(ks), km_df["inertia"], "o-")
        ax[0].set(title="K-Means: метод локтя", xlabel="k", ylabel="inertia")
        ax[1].plot(list(ks), km_df["silhouette"], "o-", label="silhouette")
        ax[1].plot(list(ks), km_df["ARI"], "s-", label="ARI")
        ax[1].set(title="K-Means: качество от k", xlabel="k")
        ax[1].legend()
        plt.tight_layout()
        plt.savefig(f"{OUT}/01_kmeans.png", dpi=150)
        plt.close()

        # --- Эксперимент 2: Agglomerative --------------------------------------
        print("\n== Agglomerative ==")
        cfg = [{"k": k, "linkage": l} for l in ("ward", "complete", "average") for k in ks]
        ag_df, ag_labels = run_grid("Agglomerative", X, y_true, cfg, fit_agglo)
        results.append(ag_df)

        # --- Эксперимент 3: DBSCAN ---------------------------------------------
        print("\n== DBSCAN ==")
        kdist = np.sort(NearestNeighbors(n_neighbors=10).fit(X).kneighbors(X)[0][:, -1])
        plt.figure(figsize=(6, 4))
        plt.plot(kdist)
        plt.title("DBSCAN: график k-расстояний (k=10)")
        plt.xlabel("объекты (отсортированы)")
        plt.ylabel("расстояние до 10-го соседа")
        plt.tight_layout()
        plt.savefig(f"{OUT}/02_dbscan_kdist.png", dpi=150)
        plt.close()

        eps_grid = np.unique(np.round(np.quantile(kdist, [0.5, 0.65, 0.8, 0.9, 0.95, 0.98]), 2))
        cfg = [{"eps": float(e), "min_samples": m} for e in eps_grid for m in (5, 10, 20)]
        db_df, db_labels = run_grid("DBSCAN", X, y_true, cfg, fit_dbscan)
        results.append(db_df)

        # --- Сводка ------------------------------------------------------------
        all_res = pd.concat(results, ignore_index=True)
        all_res.to_csv(f"{OUT}/all_experiments.csv", index=False, encoding="utf-8-sig")

        all_labels = {"KMeans": km_labels, "Agglomerative": ag_labels, "DBSCAN": db_labels}
        best_rows = []
        for name, grp in all_res.groupby("algorithm"):
            g = grp.dropna(subset=["silhouette"])
            if name == "DBSCAN":  # отсекаем вырожденные решения (почти всё - шум / 1 кластер)
                g = g[(g["noise_%"] < 50) & (g["n_clusters"] >= 2)]
            if g.empty:
                continue
            best_rows.append(g.loc[g["silhouette"].idxmax()])  # подбор по внутренней метрике
        best = pd.DataFrame(best_rows).sort_values("silhouette", ascending=False)
        best.to_csv(f"{OUT}/best_by_algorithm.csv", index=False, encoding="utf-8-sig")
        print("\n===== Лучшие конфигурации (отбор по silhouette) =====")
        print(best[["algorithm", "params", "n_clusters", "noise_%", "silhouette",
                    "ARI", "NMI", "V-measure"]].round(3).to_string(index=False))

        # --- Визуализация (t-SNE) ----------------------------------------------
        print("\nСтрою t-SNE (1-2 минуты)...")
        emb = TSNE(n_components=2, perplexity=30, random_state=RANDOM_STATE,
                   init="pca").fit_transform(PCA(n_components=30, random_state=RANDOM_STATE).fit_transform(X))

        panels = [("Истинные классы (ham/spam)", y_true)]
        for _, row in best.iterrows():
            panels.append((f"{row['algorithm']}\n{row['params']}", all_labels[row["algorithm"]][row["params"]]))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.5))
        for ax, (title, lab) in zip(np.atleast_1d(axes), panels):
            ax.scatter(emb[:, 0], emb[:, 1], c=lab, s=3, cmap="tab10")
            ax.set_title(title, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout()
        plt.savefig(f"{OUT}/03_tsne_best.png", dpi=150)
        plt.close()

        # --- Сравнение метрик лучших --------------------------------------------
        ax = best.set_index("algorithm")[["silhouette", "ARI", "NMI", "V-measure"]].plot.bar(
            figsize=(8, 4), rot=15)
        ax.set_title("Сравнение лучших конфигураций алгоритмов")
        plt.tight_layout()
        plt.savefig(f"{OUT}/04_compare_best.png", dpi=150)
        plt.close()

        k_best = int(best[best["algorithm"] == "KMeans"]["params"].iloc[0].split(":")[1].strip(" }"))
        lab = km_labels[f"{{'k': {k_best}}}"]
        terms = np.array(tfidf.get_feature_names_out())
        print(f"\n===== K-Means (k={k_best}): состав кластеров и топ-слова =====")
        print(pd.crosstab(lab, df["label"], rownames=["кластер"]))
        pd.crosstab(lab, df["label"], rownames=["кластер"]).to_csv(
            f"{OUT}/kmeans_best_crosstab.csv", encoding="utf-8-sig")
        for c in sorted(set(lab)):
            mean_tfidf = np.asarray(X_tfidf[lab == c].mean(axis=0)).ravel()
            print(f"  кластер {c} (n={int((lab == c).sum())}):", ", ".join(terms[mean_tfidf.argsort()[::-1][:8]]))

        print(f"\nГотово. Графики и таблицы лежат в папке '{OUT}/'.")


    if __name__ == "__main__":
        main()