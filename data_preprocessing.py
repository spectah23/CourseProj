"""Модуль подготовки данных и NLP-анализа эмоционального контекста фильмов.
"""

import os
import logging
from typing import Tuple, List, Dict, Optional
import numpy as np
import pandas as pd

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Целевые эмоции для анализа настроения
TARGET_EMOTIONS: List[str] = [
    "вдохновляющий",
    "грустный",
    "напряженный",
    "расслабляющий",
    "смешной",
]

# Англоязычные соответствия для облегченных NLI-моделей (DistilBERT/BART)
EMOTION_TRANSLATION_MAP: Dict[str, str] = {
    "вдохновляющий": "inspiring and uplifting",
    "грустный": "sad and melancholy",
    "напряженный": "tense and thrilling suspense",
    "расслабляющий": "calm, relaxing and lighthearted",
    "смешной": "funny and hilarious comedy",
}


def create_sample_datasets(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """репрезентативный демонстрационный датасет фильмов и оценок.

    Используется для автономного запуска и тестирования системы без необходимости
    ручной загрузки многогигабайтных дампов MovieLens / TMDB.

    Args:
        data_dir: Путь к директории для сохранения демонстрационных файлов.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Кортеж из двух датафреймов:
            - movies_df: Каталог фильмов (movieId, title, genres, overview).
            - ratings_df: Оценки пользователей (userId, movieId, rating, timestamp).
    """
    os.makedirs(data_dir, exist_ok=True)

    movies_data = [
        {
            "movieId": 1,
            "title": "Побег из Шоушенка (The Shawshank Redemption)",
            "genres": "Drama|Crime",
            "overview": (
                "Two imprisoned men bond over a number of years, finding solace and eventual "
                "redemption through acts of common decency. An inspiring story of hope and perseverance."
            ),
        },
        {
            "movieId": 2,
            "title": "Начало (Inception)",
            "genres": "Action|Sci-Fi|Thriller",
            "overview": (
                "A thief who steals corporate secrets through the use of dream-sharing technology "
                "is given the inverse task of planting an idea into the mind of a C.E.O. Tense, complex and mind-bending."
            ),
        },
        {
            "movieId": 3,
            "title": "Мальчишник в Вегасе (The Hangover)",
            "genres": "Comedy",
            "overview": (
                "Three buddies wake up from a bachelor party in Las Vegas, with no memory of the previous night "
                "and the bachelor missing. A hilarious, chaotic, funny adventure to retrace their steps."
            ),
        },
        {
            "movieId": 4,
            "title": "Сияние (The Shining)",
            "genres": "Horror|Drama",
            "overview": (
                "A family heads to an isolated hotel for the winter where a sinister presence influences "
                "the father into violence. Highly tense, disturbing and psychological horror."
            ),
        },
        {
            "movieId": 5,
            "title": "1+1 / Неприкасаемые (Intouchables)",
            "genres": "Comedy|Drama|Biography",
            "overview": (
                "After he becomes a quadriplegic from a paragliding accident, an aristocrat hires a young man "
                "from the projects to be his caregiver. Uplifting, heartwarming, funny and truly inspiring friendship."
            ),
        },
        {
            "movieId": 6,
            "title": "Интерстеллар (Interstellar)",
            "genres": "Adventure|Drama|Sci-Fi",
            "overview": (
                "When Earth becomes uninhabitable in the future, a farmer and ex-NASA pilot is tasked to pilot "
                "a spacecraft along with a team of researchers to find a new planet for humans. Emotional, epic and tense."
            ),
        },
        {
            "movieId": 7,
            "title": "Хатико: Самый верный друг (Hachi: A Dog's Tale)",
            "genres": "Drama|Family",
            "overview": (
                "A college professor forms an unbreakable bond with an abandoned dog. A profoundly sad, "
                "melancholy, and touching true story of loyalty, loss and eternal devotion."
            ),
        },
        {
            "movieId": 8,
            "title": "Дюплекс (Duplex)",
            "genres": "Comedy",
            "overview": (
                "A young couple thinks they found their dream home, but an annoying elderly tenant upstairs "
                "drives them to extreme and hilarious measures. A goofy, absurd and funny comedy."
            ),
        },
        {
            "movieId": 9,
            "title": "Амели (Amélie)",
            "genres": "Comedy|Romance",
            "overview": (
                "Amélie is an innocent and naive girl in Paris with her own sense of justice. She decides "
                "to help those around her and, along the way, discovers love. Peaceful, charming and relaxing."
            ),
        },
        {
            "movieId": 10,
            "title": "Остров проклятых (Shutter Island)",
            "genres": "Mystery|Thriller",
            "overview": (
                "In 1954, a U.S. Marshal investigates the disappearance of a murderer who escaped from a hospital "
                "for the criminally insane. Extremely tense, dark, suspenseful and psychological mystery."
            ),
        },
        {
            "movieId": 11,
            "title": "Тайна Коко (Coco)",
            "genres": "Animation|Adventure|Family",
            "overview": (
                "Aspiring musician Miguel, confronted with his family's ancestral ban on music, enters the Land "
                "of the Dead to find his great-great-grandfather. Touching, colorful, inspiring and tearful."
            ),
        },
        {
            "movieId": 12,
            "title": "Молчание ягнят (The Silence of the Lambs)",
            "genres": "Crime|Drama|Thriller",
            "overview": (
                "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer "
                "to catch another serial killer. Deeply intense, tense, terrifying and gritty thriller."
            ),
        },
        {
            "movieId": 13,
            "title": "День сурка (Groundhog Day)",
            "genres": "Comedy|Fantasy|Romance",
            "overview": (
                "A narcissistic TV weatherman finds himself reliving the same day over and over again in Punxsutawney. "
                "A witty, warm, funny, relaxing and philosophical romantic comedy."
            ),
        },
        {
            "movieId": 14,
            "title": "Список Шиндлера (Schindler's List)",
            "genres": "Biography|Drama|History",
            "overview": (
                "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes "
                "concerned for his Jewish workforce. Heartbreaking, deeply sad, tragic yet inspiring historic masterpiece."
            ),
        },
        {
            "movieId": 15,
            "title": "В поисках Немо (Finding Nemo)",
            "genres": "Animation|Adventure|Comedy",
            "overview": (
                "After his son is captured in the Great Barrier Reef, a timid clownfish embarks on a journey to bring him home. "
                "A joyful, relaxing, funny and heartwarming family adventure."
            ),
        },
    ]

    movies_df = pd.DataFrame(movies_data)

    ratings_records = [
        # User 1: Любитель триллеров и саспенса
        {"userId": 1, "movieId": 2, "rating": 5.0, "timestamp": 1600000001},
        {"userId": 1, "movieId": 10, "rating": 5.0, "timestamp": 1600000002},
        {"userId": 1, "movieId": 12, "rating": 4.5, "timestamp": 1600000003},
        {"userId": 1, "movieId": 4, "rating": 4.0, "timestamp": 1600000004},
        {"userId": 1, "movieId": 3, "rating": 2.0, "timestamp": 1600000005},
        # User 2: Любитель легких комедий и релакса
        {"userId": 2, "movieId": 3, "rating": 5.0, "timestamp": 1600000010},
        {"userId": 2, "movieId": 8, "rating": 4.5, "timestamp": 1600000011},
        {"userId": 2, "movieId": 13, "rating": 5.0, "timestamp": 1600000012},
        {"userId": 2, "movieId": 9, "rating": 4.0, "timestamp": 1600000013},
        {"userId": 2, "movieId": 4, "rating": 1.5, "timestamp": 1600000014},
        # User 3: Любитель драм и вдохновляющих сюжетов
        {"userId": 3, "movieId": 1, "rating": 5.0, "timestamp": 1600000020},
        {"userId": 3, "movieId": 14, "rating": 5.0, "timestamp": 1600000021},
        {"userId": 3, "movieId": 5, "rating": 4.5, "timestamp": 1600000022},
        {"userId": 3, "movieId": 6, "rating": 5.0, "timestamp": 1600000023},
        {"userId": 3, "movieId": 7, "rating": 4.5, "timestamp": 1600000024},
        # User 4: Семейное кино и анимация
        {"userId": 4, "movieId": 11, "rating": 5.0, "timestamp": 1600000030},
        {"userId": 4, "movieId": 15, "rating": 5.0, "timestamp": 1600000031},
        {"userId": 4, "movieId": 5, "rating": 4.0, "timestamp": 1600000032},
        {"userId": 4, "movieId": 13, "rating": 4.5, "timestamp": 1600000033},
        # User 5: Sci-Fi и интеллектуальное кино
        {"userId": 5, "movieId": 2, "rating": 5.0, "timestamp": 1600000040},
        {"userId": 5, "movieId": 6, "rating": 4.5, "timestamp": 1600000041},
        {"userId": 5, "movieId": 1, "rating": 4.0, "timestamp": 1600000042},
    ]

    ratings_df = pd.DataFrame(ratings_records)

    movies_path = os.path.join(data_dir, "movies.csv")
    ratings_path = os.path.join(data_dir, "ratings.csv")

    movies_df.to_csv(movies_path, index=False, encoding="utf-8")
    ratings_df.to_csv(ratings_path, index=False, encoding="utf-8")
    logger.info("Созданы демонстрационные наборы данных: %s, %s", movies_path, ratings_path)

    return movies_df, ratings_df


def load_and_clean_data(
    movies_path: str = "data/movies.csv",
    ratings_path: str = "data/ratings.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Загружает датасеты фильмов и пользовательских оценок, выполняя базовую очистку данных.

    Args:
        movies_path: Путь к файлу с каталогом фильмов (CSV).
        ratings_path: Путь к файлу с оценками пользователей (CSV).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Очищенные датафреймы фильмов и рейтингов.
    """
    if not os.path.exists(movies_path) or not os.path.exists(ratings_path):
        logger.warning("Исходные файлы не найдены. Выполняется генерация демонстрационного датасета...")
        data_dir = os.path.dirname(movies_path) or "data"
        return create_sample_datasets(data_dir=data_dir)

    logger.info("Загрузка данных из: %s и %s", movies_path, ratings_path)
    movies_df = pd.read_csv(movies_path)
    ratings_df = pd.read_csv(ratings_path)

    # Очистка датафрейма фильмов
    initial_movies_len = len(movies_df)
    movies_df = movies_df.drop_duplicates(subset=["movieId"]).copy()
    if len(movies_df) < initial_movies_len:
        logger.info("Удалено дубликатов фильмов: %d", initial_movies_len - len(movies_df))

    if "overview" not in movies_df.columns:
        movies_df["overview"] = ""
    else:
        movies_df["overview"] = movies_df["overview"].fillna("").astype(str).str.strip()

    if "genres" not in movies_df.columns:
        movies_df["genres"] = ""
    else:
        movies_df["genres"] = movies_df["genres"].fillna("").astype(str).str.strip()

    movies_df["title"] = movies_df["title"].fillna("Без названия").astype(str)
    movies_df["movieId"] = movies_df["movieId"].astype(int)

    # Очистка датафрейма рейтингов
    ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"]).copy()
    ratings_df["userId"] = ratings_df["userId"].astype(int)
    ratings_df["movieId"] = ratings_df["movieId"].astype(int)
    ratings_df["rating"] = ratings_df["rating"].astype(float)

    valid_movie_ids = set(movies_df["movieId"])
    ratings_df = ratings_df[ratings_df["movieId"].isin(valid_movie_ids)].copy()

    logger.info("Данные успешно очищены. Фильмов: %d, Рейтингов: %d", len(movies_df), len(ratings_df))
    return movies_df, ratings_df


def compute_fallback_emotions(text: str) -> Dict[str, float]:
    """Эвристический расчет эмоционального профиля по ключевым словам.

    Args:
        text: Текст описания и жанров фильма.

    Returns:
        Dict[str, float]: Словарь {эмоция: нормализованная_вероятность}.
    """
    text_lower = text.lower()
    keywords = {
        "вдохновляющий": ["inspire", "inspiring", "uplifting", "hope", "faith", "dream", "heartwarming", "triumph", "побег", "верность"],
        "грустный": ["sad", "tragedy", "tragic", "loss", "death", "crying", "tear", "melancholy", "grief", "собака", "драма"],
        "напряженный": ["thriller", "action", "suspense", "tense", "dark", "fear", "killer", "mystery", "crime", "ужас", "триллер"],
        "расслабляющий": ["peaceful", "calm", "relax", "charming", "gentle", "quiet", "innocent", "warm", "париж", "любовь"],
        "смешной": ["comedy", "funny", "hilarious", "laugh", "humor", "goofy", "chaotic", "fun", "комедия", "вегас"],
    }

    raw_scores = {}
    for emotion, words in keywords.items():
        score = sum(text_lower.count(w) for w in words)
        raw_scores[emotion] = float(score) + 0.1

    total = sum(raw_scores.values())
    return {emotion: round(score / total, 4) for emotion, score in raw_scores.items()}


def extract_emotional_profiles(
    movies_df: pd.DataFrame,
    cache_path: str = "data/movie_emotions.csv",
    model_name: str = "typeform/distilbert-base-uncased-mnli",
    use_transformers: bool = True
) -> pd.DataFrame:
    """Извлекает и кэширует эмоциональный вектор вероятностей для каждого фильма.

    Args:
        movies_df: Датафрейм фильмов с колонками 'movieId', 'title', 'genres', 'overview'.
        cache_path: Путь к кэш-файлу с вычисленными вероятностями.
        model_name: Идентификатор предобученной NLI-модели на Hugging Face Hub.
        use_transformers: Флаг использования глубоких нейросетей.

    Returns:
        pd.DataFrame: Датафрейм с нормализованными вероятностями целевых эмоций.
    """
    if os.path.exists(cache_path):
        logger.info("Загрузка эмоциональных профилей из кэша: %s", cache_path)
        cached_df = pd.read_csv(cache_path)
        if set(movies_df["movieId"]).issubset(set(cached_df["movieId"])):
            return cached_df

    logger.info("Кэш не найден или устарел. Запуск инференса эмоционального классификатора...")
    records: List[Dict[str, float]] = []

    classifier = None
    if use_transformers:
        try:
            from transformers import pipeline
            logger.info("Инициализация NLP пайплайна zero-shot-classification на базе '%s'...", model_name)
            classifier = pipeline("zero-shot-classification", model=model_name, device=-1)
        except Exception as exc:
            logger.warning("Не удалось загрузить модель Transformers (%s). Переключение на эвристический fallback.", exc)
            classifier = None

    candidate_labels = [EMOTION_TRANSLATION_MAP[e] for e in TARGET_EMOTIONS]

    for _, row in movies_df.iterrows():
        movie_id = int(row["movieId"])
        combined_text = f"{row['title']}. Genres: {row['genres']}. Overview: {row['overview']}"

        if classifier is not None and len(row["overview"].strip()) > 0:
            try:
                result = classifier(
                    combined_text,
                    candidate_labels=candidate_labels,
                    multi_label=False
                )
                label_to_score = dict(zip(result["labels"], result["scores"]))
                emotion_dict = {
                    emotion: float(label_to_score[EMOTION_TRANSLATION_MAP[emotion]])
                    for emotion in TARGET_EMOTIONS
                }
            except Exception as exc:
                logger.error("Ошибка классификации для movieId %d: %s. Применяем fallback.", movie_id, exc)
                emotion_dict = compute_fallback_emotions(combined_text)
        else:
            emotion_dict = compute_fallback_emotions(combined_text)

        record = {"movieId": movie_id}
        record.update(emotion_dict)
        records.append(record)

    emotions_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    emotions_df.to_csv(cache_path, index=False, encoding="utf-8")
    logger.info("Эмоциональные профили успешно сохранены в кэш: %s", cache_path)
    return emotions_df


def compute_and_cache_movie_embeddings(
    movies_df: pd.DataFrame,
    cache_path: str = "data/movie_embeddings.npy",
    model_name: str = "all-MiniLM-L6-v2"
) -> np.ndarray:
    """Генерирует и кэширует 384-мерные семантические LLM-эмбеддинги синопсисов фильмов .

    Использует легковесную трансформерную архитектуру Sentence-BERT (MiniLM-L6-v2),
    которая фиксирует глубокие тематические и контекстные взаимосвязи между сюжетами.

    Args:
        movies_df: Каталог фильмов с полями 'title', 'genres', 'overview'.
        cache_path: Путь к бинарному файлу NumPy (.npy) для сохранения эмбеддингов.
        model_name: Имя предобученной модели SentenceTransformer на Hugging Face.

    Returns:
        np.ndarray: Плотная матрица L2-нормализованных эмбеддингов формы (N_movies, 384).
    """
    if os.path.exists(cache_path):
        logger.info("Загрузка готовых семантических эмбеддингов из кэша: %s", cache_path)
        embeddings = np.load(cache_path)
        if len(embeddings) == len(movies_df):
            return embeddings

    logger.info("Генерация семантических эмбеддингов с помощью модели '%s'...", model_name)
    try:
        from sentence_transformers import SentenceTransformer
        sbert_model = SentenceTransformer(model_name)
    except Exception as exc:
        logger.error("Не удалось инициализировать SentenceTransformer (%s). Используется нулевой массив.", exc)
        return np.zeros((len(movies_df), 384), dtype=np.float32)

    texts = [
        f"{row['title']}. Genres: {row['genres']}. Overview: {row['overview']}"
        for _, row in movies_df.iterrows()
    ]

    # Кодирование с L2-нормализацией (косинусное сходство = матричное умножение dot product)
    embeddings = sbert_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, embeddings)
    logger.info("Семантические эмбеддинги сохранены в %s! Форма матрицы: %s", cache_path, embeddings.shape)
    return embeddings


if __name__ == "__main__":
    logger.info("Запуск модуля data_preprocessing в автономном режиме...")
    movies, ratings = load_and_clean_data()
    emotions = extract_emotional_profiles(movies)
    embeddings = compute_and_cache_movie_embeddings(movies)
    print("\n Пример каталога фильмов ")
    print(movies[["movieId", "title", "genres"]].head())
    print("\n Пример рассчитанных эмоциональных профилей ")
    print(emotions.head())
    print("\n Форма матрицы LLM-эмбеддингов ", embeddings.shape)
