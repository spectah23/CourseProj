"""Скрипт автоматической загрузки и подготовки реальных датасетов MovieLens и TMDB.

Объединяет официальный академический бенчмарк MovieLens (100 000 оценок пользователей)
с метаданными TMDB 5000 (детальные синопсисы и описания для NLP-анализа).
"""

import os
import io
import shutil
import zipfile
import logging
from typing import Tuple
import pandas as pd
import requests

from data_preprocessing import extract_emotional_profiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
TMDB_URL = "https://raw.githubusercontent.com/rengalv/Movies-Data-Analysis-Grab-a-Popcorn/master/tmdb_5000_movies.csv"


def download_and_merge_datasets(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Скачивает MovieLens Latest Small и TMDB 5000, объединяет их и сохраняет в проект.

    Args:
        data_dir: Директория для сохранения итоговых датасетов.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (movies_df, ratings_df).
    """
    os.makedirs(data_dir, exist_ok=True)

    # 1. Резервное копирование демо-файлов (если они есть)
    backup_dir = os.path.join(data_dir, "demo_backup")
    for fname in ["movies.csv", "ratings.csv", "movie_emotions.csv"]:
        src = os.path.join(data_dir, fname)
        if os.path.exists(src) and not os.path.exists(os.path.join(backup_dir, fname)):
            os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(src, os.path.join(backup_dir, fname))
            logger.info("Демо-файл %s скопирован в бэкап: %s", fname, backup_dir)

    # 2. Загрузка MovieLens Latest Small
    logger.info("Загрузка MovieLens Latest Small (~1 МБ)...")
    resp_ml = requests.get(MOVIELENS_URL, timeout=40)
    resp_ml.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp_ml.content)) as zf:
        with zf.open("ml-latest-small/movies.csv") as f_mov:
            ml_movies = pd.read_csv(f_mov)
        with zf.open("ml-latest-small/ratings.csv") as f_rat:
            ml_ratings = pd.read_csv(f_rat)
        with zf.open("ml-latest-small/links.csv") as f_lnk:
            ml_links = pd.read_csv(f_lnk)

    logger.info("MovieLens загружен: %d фильмов, %d оценок.", len(ml_movies), len(ml_ratings))

    # 3. Загрузка TMDB 5000 (описания, бюджеты, теги)
    logger.info("Загрузка метаданных TMDB 5000 (~1.6 МБ)...")
    resp_tmdb = requests.get(TMDB_URL, timeout=40)
    resp_tmdb.raise_for_status()
    tmdb_df = pd.read_csv(io.StringIO(resp_tmdb.text))
    logger.info("TMDB 5000 загружен: %d записей.", len(tmdb_df))

    # 4. Объединение по tmdbId
    ml_links["tmdbId"] = pd.to_numeric(ml_links["tmdbId"], errors="coerce")
    valid_links = ml_links.dropna(subset=["tmdbId"]).copy()
    valid_links["tmdbId"] = valid_links["tmdbId"].astype(int)

    tmdb_subset = tmdb_df[["id", "overview", "tagline", "vote_average", "vote_count"]].copy()
    tmdb_subset = tmdb_subset.rename(columns={"id": "tmdbId"})

    # Объединяем названия и жанры MovieLens со связками TMDB
    merged = ml_movies.merge(valid_links[["movieId", "tmdbId"]], on="movieId", how="inner")
    merged = merged.merge(tmdb_subset, on="tmdbId", how="inner")

    # 5. Очистка и фильтрация
    # Заполнение пропусков в описаниях
    merged["overview"] = merged["overview"].fillna("").astype(str)
    merged["tagline"] = merged["tagline"].fillna("").astype(str)
    # Если есть слоган, добавляем его в описание для улучшения NLP TF-IDF
    merged["overview"] = merged.apply(
        lambda r: f"{r['tagline']}. {r['overview']}".strip(". ") if r["tagline"] else r["overview"],
        axis=1
    )

    # Оставляем только фильмы с осмысленным описанием (длиной > 20 символов)
    merged = merged[merged["overview"].str.len() > 20].copy()
    merged = merged.drop_duplicates(subset=["movieId"]).copy()

    # Итоговый датасет фильмов
    final_movies = merged[["movieId", "title", "genres", "overview"]].copy()
    final_movies = final_movies.sort_values(by="movieId").reset_index(drop=True)

    # Итоговый датасет рейтингов: только для тех фильмов, которые вошли в каталог
    valid_movie_ids = set(final_movies["movieId"])
    final_ratings = ml_ratings[ml_ratings["movieId"].isin(valid_movie_ids)].copy()
    final_ratings = final_ratings[["userId", "movieId", "rating", "timestamp"]].reset_index(drop=True)

    logger.info(
        "Итог объединения: %d фильмов с описаниями, %d оценок от %d пользователей.",
        len(final_movies),
        len(final_ratings),
        final_ratings["userId"].nunique()
    )

    # 6. Сохранение в data/
    movies_path = os.path.join(data_dir, "movies.csv")
    ratings_path = os.path.join(data_dir, "ratings.csv")
    emotions_path = os.path.join(data_dir, "movie_emotions.csv")

    final_movies.to_csv(movies_path, index=False, encoding="utf-8")
    final_ratings.to_csv(ratings_path, index=False, encoding="utf-8")
    logger.info("Сохранены обновленные файлы: %s, %s", movies_path, ratings_path)

    # 7. Пересчет эмоциональных профилей и кэширование
    if os.path.exists(emotions_path):
        os.remove(emotions_path)
        logger.info("Старый кэш эмоций удален.")

    logger.info("Генерация эмоциональных профилей для %d фильмов...", len(final_movies))
    extract_emotional_profiles(final_movies, cache_path=emotions_path)
    logger.info("Эмоциональные профили успешно рассчитаны и сохранены в %s!", emotions_path)

    return final_movies, final_ratings


if __name__ == "__main__":
    download_and_merge_datasets(data_dir="data")
    print("\n Реальный датасет интегрирован ")