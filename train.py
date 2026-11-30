"""Модуль обучения, валидации (RMSE, MAE, Precision@10, Recall@10, NDCG@10) и сериализации.
"""

import os
import pickle
import logging
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

from data_preprocessing import (
    load_and_clean_data,
    extract_emotional_profiles,
    compute_and_cache_movie_embeddings
)
from recommender import (
    ContentBasedModel,
    HybridRecommender,
    train_collaborative_model,
    predict_user_rating,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_collaborative_model(
    ratings_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42
) -> Dict[str, Any]:
    """валидация"""
    logger.info("Разделение данных на Train (80%%) и Test (20%%) для оценки RMSE/MAE...")
    train_df, test_df = train_test_split(ratings_df, test_size=test_size, random_state=random_state)

    eval_model, is_surprise = train_collaborative_model(train_df)
    engine_name = "scikit-surprise SVD" if is_surprise else "FallbackSVDModel (NumPy FunkSVD SGD)"

    actuals = []
    predictions = []
    for _, row in test_df.iterrows():
        u_id = int(row["userId"])
        m_id = int(row["movieId"])
        actuals.append(float(row["rating"]))
        predictions.append(predict_user_rating(eval_model, is_surprise, u_id, m_id))

    rmse = float(root_mean_squared_error(actuals, predictions))
    mae = float(mean_absolute_error(actuals, predictions))

    logger.info("=" * 60)
    logger.info("ТАБЛИЦА 3.2 — ВАЛИДАЦИЯ КОЛЛАБОРАТИВНОЙ МОДЕЛИ (%s):", engine_name)
    logger.info("Train (80%%): %d оценок | Test (20%%): %d оценок", len(train_df), len(test_df))
    logger.info("RMSE: %.4f | MAE: %.4f", rmse, mae)
    logger.info("=" * 60)

    return {"rmse": rmse, "mae": mae, "svd_engine": engine_name}


def _temporal_user_split(
    ratings_df: pd.DataFrame,
    test_ratio: float = 0.20,
    min_ratings: int = 10
) -> tuple:
    """ первые 80% — Train, последние 20% — Test."""
    train_parts = []
    test_parts = []
    sort_col = "timestamp" if "timestamp" in ratings_df.columns else "movieId"

    for _, grp in ratings_df.groupby("userId"):
        grp_sorted = grp.sort_values(by=sort_col)
        n = len(grp_sorted)
        if n < min_ratings:
            train_parts.append(grp_sorted)
            continue
        split_idx = max(1, int(round(n * (1.0 - test_ratio))))
        train_parts.append(grp_sorted.iloc[:split_idx])
        test_parts.append(grp_sorted.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=ratings_df.columns)
    return train_df, test_df


def _ndcg_at_k(recommended: List[int], relevant: set, k: int) -> float:
    
    dcg = 0.0
    for rank, m_id in enumerate(recommended[:k], start=1):
        if m_id in relevant:
            dcg += 1.0 / np.log2(rank + 1.0)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_ranking_models(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    embeddings: Optional[np.ndarray],
    k: int = 10,
    rel_threshold: float = 4.0
) -> Dict[str, Dict[str, float]]:
    """Precision@K, Recall@K и NDCG@K на временном разбиении для :
    1)  (TF-IDF)
    2)  (SBERT)
    3) (SBERT и SVD)
    """
    logger.info("Оценка качества ранжирования Top-%d на временном разбиении (последние 20%% оценок)...", k)
    train_df, test_df = _temporal_user_split(ratings_df, test_ratio=0.20, min_ratings=10)

    content_model = ContentBasedModel(movies_df, embeddings=embeddings)
    svd_model, is_surprise = train_collaborative_model(train_df)

    train_by_user: Dict[int, pd.DataFrame] = {
        int(u): grp for u, grp in train_df.groupby("userId")
    }
    test_rel_by_user: Dict[int, set] = {}
    for u, grp in test_df[test_df["rating"] >= rel_threshold].groupby("userId"):
        test_rel_by_user[int(u)] = set(int(m) for m in grp["movieId"])

    configs = ["tfidf", "sbert", "hybrid"]
    acc = {cfg: {"p": [], "r": [], "ndcg": []} for cfg in configs}

    for u_id, rel_set in test_rel_by_user.items():
        if not rel_set or u_id not in train_by_user:
            continue

        u_train = train_by_user[u_id]
        seen = set(int(m) for m in u_train["movieId"])
        liked = u_train[u_train["rating"] >= 3.5].sort_values(by="rating", ascending=False)
        if liked.empty:
            liked = u_train.sort_values(by="rating", ascending=False)
        anchors = [int(m) for m in liked["movieId"].head(5).tolist()]
        if not anchors:
            continue

        # 1) Контентный профиль (TF-IDF)
        tfidf_scores: Dict[int, float] = {}
        for m_id in anchors:
            for sim_id, sc in content_model.get_similar_movies(m_id, top_k=25, engine="tfidf"):
                if sim_id not in seen:
                    tfidf_scores[sim_id] = tfidf_scores.get(sim_id, 0.0) + sc
        top_tfidf = [m for m, _ in sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)[:k]]

        # 2) Семантический профиль (SBERT)
        sbert_scores: Dict[int, float] = {}
        for m_id in anchors:
            for sim_id, sc in content_model.get_similar_movies(m_id, top_k=25, engine="sbert"):
                if sim_id not in seen:
                    sbert_scores[sim_id] = sbert_scores.get(sim_id, 0.0) + sc
        sbert_sorted = sorted(sbert_scores.items(), key=lambda x: x[1], reverse=True)
        top_sbert = [m for m, _ in sbert_sorted[:k]]

        # 3) Гибридный алгоритм (SBERT пул до 100 кандидатов + переранжирование SVD)
        cand_pool = [m for m, _ in sbert_sorted[:100]]
        hybrid_scored = [
            (m, predict_user_rating(svd_model, is_surprise, u_id, m))
            for m in cand_pool
        ]
        top_hybrid = [m for m, _ in sorted(hybrid_scored, key=lambda x: x[1], reverse=True)[:k]]

        for cfg, recs in [("tfidf", top_tfidf), ("sbert", top_sbert), ("hybrid", top_hybrid)]:
            hits = len(set(recs) & rel_set)
            acc[cfg]["p"].append(hits / k)
            acc[cfg]["r"].append(hits / len(rel_set))
            acc[cfg]["ndcg"].append(_ndcg_at_k(recs, rel_set, k))

    summary: Dict[str, Dict[str, float]] = {}
    labels = {
        "tfidf": "Контентный профиль (TF-IDF)",
        "sbert": "Семантический профиль (SBERT)",
        "hybrid": "Гибридный алгоритм (SBERT и SVD)",
    }

    print("\n" + "=" * 74)
    print(f"ТАБЛИЦА 3.3 — ОЦЕНКА КАЧЕСТВА РАНЖИРОВАНИЯ (Top-{k}, пользователей: {len(acc['hybrid']['p'])})")
    print("-" * 74)
    print(f"{'Конфигурация алгоритма':<36} | {'Precision@10':>12} | {'Recall@10':>10} | {'NDCG@10':>10}")
    print("-" * 74)
    for cfg in configs:
        p_mean = float(np.mean(acc[cfg]["p"])) if acc[cfg]["p"] else 0.0
        r_mean = float(np.mean(acc[cfg]["r"])) if acc[cfg]["r"] else 0.0
        n_mean = float(np.mean(acc[cfg]["ndcg"])) if acc[cfg]["ndcg"] else 0.0
        summary[cfg] = {"precision": p_mean, "recall": r_mean, "ndcg": n_mean}
        print(f"{labels[cfg]:<36} | {p_mean:>12.4f} | {r_mean:>10.4f} | {n_mean:>10.4f}")
    print("=" * 74 + "\n")

    return summary


def train_and_save_pipeline(
    model_save_path: str = "models/hybrid_model.pkl",
    data_dir: str = "data"
) -> HybridRecommender:
    """Полный цикл обучения, валидации (RMSE, MAE, Top-10) и сериализации модели."""
    logger.info(" ЭТАП 1: Загрузка и верификация данных ")
    movies_df, ratings_df = load_and_clean_data(
        movies_path=os.path.join(data_dir, "movies.csv"),
        ratings_path=os.path.join(data_dir, "ratings.csv")
    )
    emotions_df = extract_emotional_profiles(
        movies_df,
        cache_path=os.path.join(data_dir, "movie_emotions.csv")
    )

    logger.info(" ЭТАП 2: Семантические эмбеддинги синопсисов  ")
    embeddings = compute_and_cache_movie_embeddings(
        movies_df,
        cache_path=os.path.join(data_dir, "movie_embeddings.npy")
    )

    logger.info(" ЭТАП 3: Валидация точности прогноза (RMSE, MAE) ")
    metrics = evaluate_collaborative_model(ratings_df)

    logger.info(" ЭТАП 4: Оценка качества ранжирования (Precision@10, Recall@10, NDCG@10) ")
    ranking_metrics = evaluate_ranking_models(movies_df, ratings_df, embeddings, k=10)
    metrics["ranking"] = ranking_metrics

    logger.info(" ЭТАП 5: Обучение финальной гибридной модели ")
    recommender = HybridRecommender(
        movies_df=movies_df,
        ratings_df=ratings_df,
        emotions_df=emotions_df,
        embeddings=embeddings
    )
    recommender.metrics = metrics

    logger.info("ЭТАП 6: Сериализация модели в %s ---", model_save_path)
    os.makedirs(os.path.dirname(model_save_path) or ".", exist_ok=True)
    with open(model_save_path, "wb") as f_out:
        pickle.dump(recommender, f_out, protocol=pickle.HIGHEST_PROTOCOL)

    file_size_mb = os.path.getsize(model_save_path) / (1024 * 1024)
    logger.info("Модель успешно сохранена! Размер файла: %.2f МБ", file_size_mb)
    return recommender


if __name__ == "__main__":
    logger.info("Запуск процесса обучения и комплексной валидации ")
    train_and_save_pipeline()
    print("\n✅ Обучение и валидация завершены")
