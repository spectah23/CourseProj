"""Модуль рекомендательных алгоритмов: SVD, TF-IDF, SBERT (LLM) и гибридизация.
"""

import logging
from typing import List, Optional, Tuple, Dict, Set, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Попытка импорта Surprise с fallback-механизмом
try:
    from surprise import Dataset, Reader, SVD
    SURPRISE_INSTALLED = True
except ImportError:
    SURPRISE_INSTALLED = False
    logger.warning(
        "Библиотека 'scikit-surprise' не найдена. "
        "Будет использована кроссплатформенная матричная факторизация NumPy FunkSVD (FallbackSVDModel)."
    )




class FallbackSVDModel:
    """Кроссплатформенная модель регуляризованной матричной факторизации (FunkSVD) на NumPy.

    Оптимизирует ту же целевую функцию со смещениями и L2-регуляризацией, что и scikit-surprise SVD:
        r_hat(u, i) = mu + b_u + b_i + p_u^T * q_i
    Обучается мини-батчевым стохастическим градиентным спуском (SGD) исключительно по
    наблюдаемым оценкам и не требует компиляции C++ расширений.
    """

    def __init__(
        self,
        n_factors: int = 50,
        n_epochs: int = 25,
        lr: float = 0.012,
        reg: float = 0.05,
        batch_size: int = 256,
        random_state: int = 42
    ) -> None:
        self.n_factors: int = n_factors
        self.n_epochs: int = n_epochs
        self.lr: float = lr
        self.reg: float = reg
        self.batch_size: int = batch_size
        self.random_state: int = random_state

        self.global_mean: float = 3.5
        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.bu: Optional[np.ndarray] = None
        self.bi: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.Q: Optional[np.ndarray] = None

    def fit(self, ratings_df: pd.DataFrame) -> "FallbackSVDModel":
        """Обучает смещения b_u, b_i и латентные факторы P, Q методом SGD."""
        rng = np.random.default_rng(self.random_state)
        df = ratings_df[["userId", "movieId", "rating"]]
        self.global_mean = float(df["rating"].mean())

        u_ids, u_inv = np.unique(df["userId"].to_numpy(dtype=np.int64), return_inverse=True)
        m_ids, m_inv = np.unique(df["movieId"].to_numpy(dtype=np.int64), return_inverse=True)
        r_vals = df["rating"].to_numpy(dtype=np.float32)

        self.user_to_idx = {int(u): idx for idx, u in enumerate(u_ids)}
        self.item_to_idx = {int(m): idx for idx, m in enumerate(m_ids)}

        n_u, n_i = len(u_ids), len(m_ids)
        k = self.n_factors

        bu = np.zeros(n_u, dtype=np.float32)
        bi = np.zeros(n_i, dtype=np.float32)
        P = rng.normal(0.0, 0.05, size=(n_u, k)).astype(np.float32)
        Q = rng.normal(0.0, 0.05, size=(n_i, k)).astype(np.float32)

        mu = np.float32(self.global_mean)
        lr = np.float32(self.lr)
        reg = np.float32(self.reg)
        n = len(r_vals)
        bs = self.batch_size

        for _ in range(self.n_epochs):
            perm = rng.permutation(n)
            u_p = u_inv[perm]
            m_p = m_inv[perm]
            r_p = r_vals[perm]

            for start in range(0, n, bs):
                ub = u_p[start:start + bs]
                mb = m_p[start:start + bs]
                rb = r_p[start:start + bs]

                pu = P[ub]
                qi = Q[mb]
                pred = mu + bu[ub] + bi[mb] + np.sum(pu * qi, axis=1)
                err = rb - pred

                np.add.at(bu, ub, lr * (err - reg * bu[ub]))
                np.add.at(bi, mb, lr * (err - reg * bi[mb]))
                np.add.at(P, ub, lr * (err[:, None] * qi - reg * pu))
                np.add.at(Q, mb, lr * (err[:, None] * pu - reg * qi))

        self.bu = bu
        self.bi = bi
        self.P = P
        self.Q = Q
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Возвращает персонализированный прогноз оценки mu + b_u + b_i + p_u^T q_i."""
        u_idx = self.user_to_idx.get(int(user_id))
        i_idx = self.item_to_idx.get(int(movie_id))
        pred = self.global_mean
        if u_idx is not None and self.bu is not None:
            pred += float(self.bu[u_idx])
        if i_idx is not None and self.bi is not None:
            pred += float(self.bi[i_idx])
        if u_idx is not None and i_idx is not None and self.P is not None and self.Q is not None:
            pred += float(np.dot(self.P[u_idx], self.Q[i_idx]))
        return float(np.clip(pred, 0.5, 5.0))


def train_collaborative_model(ratings_df: pd.DataFrame) -> Tuple[object, bool]:
    """Обучает коллаборативную модель SVD на матрице оценок пользователей."""
    if SURPRISE_INSTALLED:
        logger.info("Обучение SVD модели с использованием scikit-surprise...")
        min_rating = float(ratings_df["rating"].min())
        max_rating = float(ratings_df["rating"].max())
        reader = Reader(rating_scale=(min_rating, max_rating))
        data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
        trainset = data.build_full_trainset()

        svd_model = SVD(n_factors=50, n_epochs=25, lr_all=0.005, reg_all=0.02, random_state=42)
        svd_model.fit(trainset)
        logger.info("SVD модель (scikit-surprise) успешно обучена.")
        return svd_model, True

    logger.info("Обучение матричной факторизации FallbackSVDModel (NumPy FunkSVD SGD)...")
    fallback_model = FallbackSVDModel(n_factors=50, n_epochs=25, lr=0.012, reg=0.05).fit(ratings_df)
    logger.info("Модель FallbackSVDModel успешно обучена (факторов: %d, эпох: %d).",
                fallback_model.n_factors, fallback_model.n_epochs)
    return fallback_model, False


def predict_user_rating(model: object, is_surprise: bool, user_id: int, movie_id: int) -> float:
    """Возвращает предсказанный рейтинг для пары (user_id, movie_id) в шкале [0.5, 5.0]."""
    if is_surprise:
        prediction = model.predict(uid=int(user_id), iid=int(movie_id))
        return float(prediction.est)
    return model.predict(user_id=int(user_id), movie_id=int(movie_id))


class ContentBasedModel:
    """Контентная рекомендательная модель с поддержкой двух движков: TF-IDF и SBERT."""

    def __init__(
        self,
        movies_df: pd.DataFrame,
        embeddings: Optional[np.ndarray] = None,
        sbert_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    ) -> None:
        self.movies_df = movies_df.copy().reset_index(drop=True)
        self.movie_id_to_idx = {int(row["movieId"]): idx for idx, row in self.movies_df.iterrows()}
        self.idx_to_movie_id = {idx: int(row["movieId"]) for idx, row in self.movies_df.iterrows()}
        self.sbert_model_name = sbert_model_name
        self._sbert_encoder: Any = None  # Ленивая инициализация (не сериализуется в .pkl)

        # 1. Построение классической матрицы TF-IDF (удвоенный вес жанров)
        combined_features = []
        for _, row in self.movies_df.iterrows():
            title_clean = str(row["title"])
            genres_clean = " ".join(str(row["genres"]).split("|"))
            overview_clean = str(row["overview"])
            text = f"{title_clean} {genres_clean} {genres_clean} {overview_clean}"
            combined_features.append(text)

        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = self.vectorizer.fit_transform(combined_features)
        self.tfidf_similarity = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        logger.info("Контентная TF-IDF матрица построена: %s", self.tfidf_matrix.shape)

        # 2. Семантические эмбеддинги на базе Sentence-BERT (MiniLM)
        self.embeddings: Optional[np.ndarray] = None
        self.sbert_similarity: Optional[np.ndarray] = None
        if embeddings is not None and len(embeddings) == len(self.movies_df):
            emb = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.embeddings = emb / norms
            self.sbert_similarity = np.dot(self.embeddings, self.embeddings.T)
            logger.info("Семантическая SBERT матрица построена: %s", self.sbert_similarity.shape)

    def __getstate__(self) -> Dict[str, Any]:
        """Исключает тяжелые веса PyTorch из сериализации pickle."""
        state = self.__dict__.copy()
        state["_sbert_encoder"] = None
        return state

    def encode_query_sbert(self, query: str) -> Optional[np.ndarray]:
        """Лениво загружает SBERT и кодирует произвольный запрос (RU/EN) в L2-вектор."""
        if self._sbert_encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info("Ленивая загрузка SBERT-энкодера: %s", self.sbert_model_name)
                self._sbert_encoder = SentenceTransformer(self.sbert_model_name)
            except Exception as exc:
                logger.warning("Не удалось загрузить SBERT-энкодер (%s). Откат к TF-IDF.", exc)
                return None

        vec = self._sbert_encoder.encode([query], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float32)

    def get_similar_movies(
        self,
        movie_id: int,
        top_k: int = 10,
        engine: str = "sbert"
    ) -> List[Tuple[int, float]]:
        """Находит K наиболее похожих фильмов по косинусному расстоянию."""
        m_id = int(movie_id)
        if m_id not in self.movie_id_to_idx:
            return []

        idx = self.movie_id_to_idx[m_id]
        if engine == "sbert" and self.sbert_similarity is not None:
            scores = self.sbert_similarity[idx]
        else:
            scores = self.tfidf_similarity[idx]

        order = np.argsort(scores)[::-1]
        res: List[Tuple[int, float]] = []
        for i in order:
            if i == idx:
                continue
            res.append((self.idx_to_movie_id[int(i)], float(scores[i])))
            if len(res) >= top_k:
                break
        return res




class HybridRecommender:
    """Гибридная рекомендательная система с персонализированным поиском и фильтром настроения."""

    def __init__(
        self,
        movies_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        emotions_df: pd.DataFrame,
        embeddings: Optional[np.ndarray] = None
    ) -> None:
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        self.emotions_df = emotions_df.copy()
        self.embeddings = embeddings
        self.metrics: Dict[str, Any] = {}

        # Инициализация моделей компонентов
        self.content_model = ContentBasedModel(self.movies_df, embeddings=self.embeddings)
        self.svd_model, self.is_surprise = train_collaborative_model(self.ratings_df)

        self.all_movie_ids: Set[int] = set(int(x) for x in self.movies_df["movieId"])
        self.known_users: Set[int] = set(int(x) for x in self.ratings_df["userId"].unique())
        self.global_mean: float = float(self.ratings_df["rating"].mean())
        self.emotions_indexed = self.emotions_df.set_index("movieId")
        self.search_output_cols = [
            "movieId", "title", "genres", "overview",
            "search_score", "cf_score_norm", "mood_score", "final_score"
        ]
        self._calculate_global_popularity()

    def _calculate_global_popularity(self) -> None:
        """Рассчитывает взвешенный рейтинг IMDb для решения проблемы холодного старта."""
        stats = self.ratings_df.groupby("movieId").agg(
            vote_count=("rating", "count"),
            vote_average=("rating", "mean")
        ).reset_index()

        c_mean = float(self.ratings_df["rating"].mean())
        m_threshold = 2.0
        stats["popularity_score"] = (
            (stats["vote_count"] / (stats["vote_count"] + m_threshold)) * stats["vote_average"]
            + (m_threshold / (stats["vote_count"] + m_threshold)) * c_mean
        )
        self.popularity_df = stats.sort_values(by="popularity_score", ascending=False)
        self.pop_lookup: Dict[int, float] = dict(
            zip(self.popularity_df["movieId"].astype(int), self.popularity_df["popularity_score"].astype(float))
        )

    def _get_user_history(self, user_id: int, min_rating: float = 3.5) -> List[int]:
        """Возвращает список фильмов, положительно оцененных пользователем."""
        user_ratings = self.ratings_df[
            (self.ratings_df["userId"] == user_id) & (self.ratings_df["rating"] >= min_rating)
        ]
        if user_ratings.empty:
            user_ratings = self.ratings_df[self.ratings_df["userId"] == user_id]

        sorted_ratings = user_ratings.sort_values(by="rating", ascending=False)
        return [int(x) for x in sorted_ratings["movieId"].tolist()]

    def _get_candidate_pool(
        self,
        user_id: int,
        pool_size: int = 100,
        engine: str = "sbert"
    ) -> List[int]:
        """Формирует пул кандидатов на основе контентной близости (SBERT или TF-IDF)."""
        user_history = self._get_user_history(user_id)
        seen_movies = set(int(x) for x in self.ratings_df[self.ratings_df["userId"] == user_id]["movieId"])

        if not user_history:
            unseen_popular = self.popularity_df[~self.popularity_df["movieId"].isin(seen_movies)]
            top_popular_ids = [int(x) for x in unseen_popular["movieId"].tolist()]
            remaining_ids = [m_id for m_id in self.all_movie_ids if m_id not in seen_movies and m_id not in top_popular_ids]
            return (top_popular_ids + remaining_ids)[:pool_size]

        candidate_scores: Dict[int, float] = {}
        anchor_movies = user_history[:5]
        k_per_anchor = max(10, pool_size // len(anchor_movies))

        for movie_id in anchor_movies:
            similar_movies = self.content_model.get_similar_movies(
                movie_id, top_k=k_per_anchor, engine=engine
            )
            for sim_id, sim_score in similar_movies:
                if sim_id not in seen_movies:
                    candidate_scores[sim_id] = candidate_scores.get(sim_id, 0.0) + sim_score

        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        candidate_pool = [m_id for m_id, _ in sorted_candidates][:pool_size]

        if len(candidate_pool) < pool_size:
            unseen_popular = self.popularity_df[
                (~self.popularity_df["movieId"].isin(seen_movies))
                & (~self.popularity_df["movieId"].isin(candidate_pool))
            ]["movieId"].tolist()
            candidate_pool.extend(int(x) for x in unseen_popular[:pool_size - len(candidate_pool)])

        return candidate_pool

    def _normalize_weights(
        self,
        weights: Tuple[float, float, float],
        mood: Optional[str]
    ) -> Tuple[float, float, float, bool, Optional[str]]:
        """Нормализует веса ранжирования с учетом активности эмоционального фильтра."""
        w_s, w_c, w_m = weights
        mood_key = mood.strip().lower() if mood else None
        valid_moods = set(self.emotions_df.columns) - {"movieId"}
        has_m = bool(mood_key and mood_key in valid_moods)

        if not has_m:
            w_m = 0.0
            sum_w = w_s + w_c
            if sum_w > 0:
                w_s, w_c = w_s / sum_w, w_c / sum_w
            else:
                w_s, w_c = 1.0, 0.0
        else:
            sum_w = w_s + w_c + w_m
            if sum_w > 0:
                w_s, w_c, w_m = w_s / sum_w, w_c / sum_w, w_m / sum_w
            else:
                w_s, w_c, w_m = 0.5, 0.3, 0.2
        return w_s, w_c, w_m, has_m, mood_key

    def recommend(
        self,
        user_id: int,
        mood: Optional[str] = None,
        n: int = 10,
        engine: str = "sbert"
    ) -> pd.DataFrame:
        """Генерирует персонализированные гибридные рекомендации с учетом настроения."""
        candidate_ids = self._get_candidate_pool(user_id=user_id, pool_size=100, engine=engine)
        if not candidate_ids:
            return pd.DataFrame()

        is_known = int(user_id) in self.known_users
        selected_mood = mood.strip().lower() if mood else None
        valid_moods = set(self.emotions_indexed.columns)
        has_mood = bool(selected_mood and selected_mood in valid_moods)

        results = []
        for m_id in candidate_ids:
            if is_known:
                base_score = predict_user_rating(self.svd_model, self.is_surprise, user_id, m_id)
            else:
                base_score = self.pop_lookup.get(m_id, self.global_mean)

            emotion_score = 0.0
            if has_mood and m_id in self.emotions_indexed.index:
                emotion_score = float(self.emotions_indexed.loc[m_id, selected_mood])

            final_score = base_score * (1.0 + emotion_score) if has_mood else base_score

            results.append({
                "movieId": m_id,
                "svd_score": round(base_score, 3),
                "emotion_score": round(emotion_score, 3),
                "final_score": round(final_score, 3),
            })

        results_df = pd.DataFrame(results).sort_values(by="final_score", ascending=False).head(n)
        final_df = results_df.merge(self.movies_df, on="movieId", how="left")
        columns_order = [
            "movieId", "title", "genres", "final_score", "svd_score", "emotion_score", "overview"
        ]
        return final_df[columns_order]

    def _fallback_empty_query(
        self,
        user_id: int,
        mood: Optional[str],
        use_personalization: bool,
        top_k: int,
        weights: Tuple[float, float, float],
        engine: str = "sbert"
    ) -> pd.DataFrame:
        """Обрабатывает пустой поисковый запрос через режим рекомендаций."""
        base_recs = self.recommend(user_id=user_id, mood=mood, n=top_k, engine=engine)
        if base_recs.empty:
            return pd.DataFrame(columns=self.search_output_cols)

        recs = base_recs.copy()
        recs["search_score"] = 0.0
        recs["cf_score_norm"] = np.clip((recs["svd_score"] - 1.0) / 4.0, 0.0, 1.0).round(4)
        recs["mood_score"] = recs["emotion_score"].round(4)

        if use_personalization:
            _, w_c, w_m, has_m, _ = self._normalize_weights(weights, mood)
            if has_m and (w_c + w_m) > 0:
                recs["final_score"] = (
                    (w_c / (w_c + w_m)) * recs["cf_score_norm"]
                    + (w_m / (w_c + w_m)) * recs["mood_score"]
                ).round(4)
            else:
                recs["final_score"] = recs["cf_score_norm"].round(4)
        else:
            recs["final_score"] = 0.0

        return recs[self.search_output_cols]

    def personalized_search(
        self,
        query: str,
        user_id: int,
        mood: Optional[str] = None,
        use_personalization: bool = True,
        top_k: int = 10,
        weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
        engine: str = "sbert"
    ) -> pd.DataFrame:
        """Выполняет персонализированный гибридный поиск фильмов по тексту (SBERT RU/EN или TF-IDF)."""
        if not query or not query.strip():
            return self._fallback_empty_query(
                user_id, mood, use_personalization, top_k, weights, engine=engine
            )

        # 1. Этап Retrieval: семантический SBERT (RU/EN) либо лексический TF-IDF
        use_sbert = (engine == "sbert" and self.content_model.embeddings is not None)
        sim: Optional[np.ndarray] = None
        threshold = 0.0

        if use_sbert:
            q_emb = self.content_model.encode_query_sbert(query)
            if q_emb is not None:
                sim = np.clip(self.content_model.embeddings @ q_emb, 0.0, 1.0)
                threshold = 0.20

        if sim is None:
            q_vec = self.content_model.vectorizer.transform([query])
            sim = cosine_similarity(q_vec, self.content_model.tfidf_matrix).flatten()
            threshold = 0.0

        pos_idx = np.where(sim > threshold)[0]
        if len(pos_idx) == 0:
            return pd.DataFrame(columns=self.search_output_cols)

        cand_idx = pos_idx[np.argsort(sim[pos_idx])[::-1]][:100]

        # 2. Нормализация весов и этап Re-ranking (SVD / IMDb WR + эмоция)
        w_s, w_c, w_m, has_m, mood_key = self._normalize_weights(weights, mood)
        is_known = int(user_id) in self.known_users

        records = []
        for idx in cand_idx:
            m_id = self.content_model.idx_to_movie_id[int(idx)]
            s_score = float(sim[idx])

            if use_personalization:
                raw = (
                    predict_user_rating(self.svd_model, self.is_surprise, user_id, m_id)
                    if is_known
                    else self.pop_lookup.get(m_id, self.global_mean)
                )
                cf_norm = float(np.clip((raw - 1.0) / 4.0, 0.0, 1.0))
            else:
                cf_norm = 0.0

            m_score = (
                float(self.emotions_indexed.loc[m_id, mood_key])
                if (has_m and use_personalization and m_id in self.emotions_indexed.index)
                else 0.0
            )

            final = (
                w_s * s_score + w_c * cf_norm + w_m * m_score
                if use_personalization
                else s_score
            )

            records.append({
                "movieId": m_id,
                "search_score": round(s_score, 4),
                "cf_score_norm": round(cf_norm, 4),
                "mood_score": round(m_score, 4),
                "final_score": round(final, 4),
            })

        res = pd.DataFrame(records).sort_values(by="final_score", ascending=False).head(top_k)
        return res.merge(self.movies_df, on="movieId", how="left")[self.search_output_cols]
