"""Тестовый скрипт проверки персонализированного текстового поиска фильмов (RU / EN).

"""

import os
import time
import pickle
import logging
from typing import Tuple
import pandas as pd

from recommender import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_recommender(model_path: str = "models/hybrid_model.pkl") -> HybridRecommender:
    """Загружает предобученный экземпляр HybridRecommender из файла .pkl."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Файл модели {model_path} не найден. Сначала выполните: python train.py"
        )
    with open(model_path, "rb") as f_in:
        return pickle.load(f_in)


def print_user_profile(recommender: HybridRecommender, user_id: int, top_k: int = 3) -> None:
    """Выводит профиль и историю высших оценок пользователя."""
    user_ratings = recommender.ratings_df[recommender.ratings_df["userId"] == user_id]
    top_ratings = user_ratings.merge(recommender.movies_df, on="movieId").sort_values(
        by="rating", ascending=False
    ).head(top_k)

    print(f"\n Профиль Пользователя #{user_id} (Топ-{top_k} любимых фильмов):")
    for _, row in top_ratings.iterrows():
        print(f"   ★ {row['rating']:.1f} | {row['title']} ({row['genres']})")


def run_search_experiment(
    recommender: HybridRecommender,
    query: str,
    user_a: int = 1,
    user_b: int = 10,
    mood: str = "напряженный",
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
    engine: str = "sbert"
) -> None:
    """Проводит эксперимент сравнительного поиска (базовый vs персонализированный для A и B)."""
    print("=" * 90)
    print(f"  ЗАПРОС «{query}» | Движок = {engine.upper()}")
    print(f"Параметры: Настроение = '{mood}', Веса (Поиск, SVD, Эмоция) = {weights}")
    print("=" * 90)

    print_user_profile(recommender, user_a, top_k=3)
    print_user_profile(recommender, user_b, top_k=3)

    t0 = time.perf_counter()
    baseline_df = recommender.personalized_search(
        query=query, user_id=user_a, mood=mood,
        use_personalization=False, top_k=5, weights=weights, engine=engine
    )
    t_base_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    user_a_df = recommender.personalized_search(
        query=query, user_id=user_a, mood=mood,
        use_personalization=True, top_k=5, weights=weights, engine=engine
    )
    t_pers_ms = (time.perf_counter() - t1) * 1000.0

    user_b_df = recommender.personalized_search(
        query=query, user_id=user_b, mood=mood,
        use_personalization=True, top_k=5, weights=weights, engine=engine
    )

    display_cols = ["title", "genres", "search_score", "final_score"]
    full_cols = ["title", "genres", "search_score", "cf_score_norm", "mood_score", "final_score"]

    print("\n" + "-" * 90)
    print(f"  БАЗОВЫЙ ПОИСК ({engine.upper()}, без персонализации) — {t_base_ms:.1f} мс:")
    print("-" * 90)
    print(baseline_df[display_cols].to_string(index=False))

    print("\n" + "-" * 90)
    print(f" ПЕРСОНАЛИЗИРОВАННАЯ ВЫДАЧА ДЛЯ ПОЛЬЗОВАТЕЛЯ #{user_a} — {t_pers_ms:.1f} мс:")
    print("-" * 90)
    print(user_a_df[full_cols].to_string(index=False))

    print("\n" + "-" * 90)
    print(f" ПЕРСОНАЛИЗИРОВАННАЯ ВЫДАЧА ДЛЯ ПОЛЬЗОВАТЕЛЯ #{user_b}:")
    print("-" * 90)
    print(user_b_df[full_cols].to_string(index=False))

    print("\n" + "=" * 90)
    top3_base = baseline_df["title"].head(3).tolist()
    top3_a = user_a_df["title"].head(3).tolist()
    top3_b = user_b_df["title"].head(3).tolist()
    print(f"• Топ-3 Базовый : {top3_base}")
    print(f"• Топ-3 User #{user_a:<2d}: {top3_a}")
    print(f"• Топ-3 User #{user_b:<2d}: {top3_b}")
    if top3_a != top3_b:
        print("перестроилась под разные профили пользователей!")
    else:
        print(" Топ-3 совпал")
    print("=" * 90)


if __name__ == "__main__":
    recommender_system = load_recommender()
    print(
        f"Загружена модель: is_surprise={recommender_system.is_surprise}, "
        f"svd_class={type(recommender_system.svd_model).__name__}"
    )

    # Тест 1: Англоязычный запрос "space" (TF-IDF)
    run_search_experiment(
        recommender=recommender_system,
        query="space",
        user_a=1,
        user_b=10,
        mood="напряженный",
        weights=(0.5, 0.3, 0.2),
        engine="tfidf"
    )

    # Тест 2: Англоязычный запрос "love" (TF-IDF)
    print("\n")
    run_search_experiment(
        recommender=recommender_system,
        query="love",
        user_a=1,
        user_b=4,
        mood="вдохновляющий",
        weights=(0.4, 0.4, 0.2),
        engine="tfidf"
    )

    # Тест 3: Русскоязычный семантический запрос (SBERT RU/EN)
    print("\n")
    run_search_experiment(
        recommender=recommender_system,
        query="выживание в космосе",
        user_a=1,
        user_b=10,
        mood="напряженный",
        weights=(0.5, 0.3, 0.2),
        engine="sbert"
    )
