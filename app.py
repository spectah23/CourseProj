"""Демонстрационный веб-интерфейс
"""

import os
import pickle
import streamlit as st
import pandas as pd
from data_preprocessing import TARGET_EMOTIONS
from recommender import HybridRecommender
from train import train_and_save_pipeline


st.set_page_config(
    page_title="CinemEmotion — Персонализированный поиск фильмов",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

#  CSS 
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FFF;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
    }
    .movie-card {
        background-color: #FFFFFF;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        border-left: 4px solid #3B82F6;
    }
    .movie-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .genre-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.8rem;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 15px;
        margin-right: 6px;
        margin-top: 4px;
    }
    .explain-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px;
        margin-top: 8px;
    }
    .taste-box {
        background-color: #F0FDF4;
        border-left: 3px solid #16A34A;
        padding: 8px 12px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Загрузка сериализованной модели...")
def load_trained_recommender(model_path: str = "models/hybrid_model.pkl") -> HybridRecommender:
    """Загружает предобученную модель из бинарного файла .pkl.

    Если файл модели не найден на диске, автоматически запускает процесс
    первичного обучения и сохранения.

    Args:
        model_path: Путь к файлу сериализованной модели.

    Returns:
        HybridRecommender: Готовый экземпляр обученной гибридной системы.
    """
    if os.path.exists(model_path):
        with open(model_path, "rb") as f_in:
            recommender = pickle.load(f_in)
            return recommender

    return train_and_save_pipeline(model_save_path=model_path)


def main() -> None:
    """Главная функция отрисовки пользовательского интерфейса Streamlit."""
    recommender = load_trained_recommender()

    # Заголовок страницы
    st.markdown('<div class="main-title">🎬 CinemEmotion: Персонализированный поиск фильмов</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Гибридная поисково-рекомендательная система с переранжированием SVD и эмоциональным фильтром</div>',
        unsafe_allow_html=True
    )

    
    # Sidebar
   
    with st.sidebar:
        st.header("Профиль пользователя")

        available_users = sorted(recommender.ratings_df["userId"].unique().tolist())
        user_mode = st.radio(
            "Режим пользователя:",
            options=["Существующий пользователь", "Новый пользователь (Холодный старт)"],
            index=0
        )

        if user_mode == "Существующий пользователь":
            user_id = st.selectbox(
                f"Выберите ID пользователя (из {len(available_users)}):",
                options=available_users,
                index=0,
                help="Каждый пользователь имеет индивидуальную историю оценок в MovieLens."
            )
        else:
            user_id = st.number_input(
                "Введите новый ID:",
                min_value=max(available_users) + 1,
                max_value=999999,
                value=max(available_users) + 1,
                help="Демонстрация работы алгоритма при холодном старте."
            )

        # Компактный блок «История вкусов пользователя»
        user_ratings = recommender.ratings_df[recommender.ratings_df["userId"] == user_id]
        if not user_ratings.empty:
            top_3_user = user_ratings.merge(recommender.movies_df, on="movieId").sort_values(
                by="rating", ascending=False
            ).head(3)
            st.caption(" **История вкусов пользователя (Топ-3):**")
            for _, r in top_3_user.iterrows():
                st.markdown(
                    f'<div class="taste-box">★ <b>{r["rating"]:.1f}</b> — {r["title"]}<br>'
                    f'<span style="color:#6B7280; font-size:0.75rem;">{r["genres"]}</span></div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("Пользователь без истории оценок (Холодный старт).")

        st.markdown("---")
        st.header("🎭 Эмоциональный контекст")
        mood_options = ["Не учитывать"] + TARGET_EMOTIONS
        selected_mood_raw = st.selectbox(
            "Настроение на вечер:",
            options=mood_options,
            index=0,
            help="Усиливает ранжирование фильмов, соответствующих вашему настроению."
        )
        selected_mood = None if selected_mood_raw == "Не учитывать" else selected_mood_raw

        st.markdown("---")
        st.header(" Персонализация")
        use_personalization = st.toggle(
            "Включить персонализацию",
            value=True,
            help="Включение SVD переранжирования под историю оценок пользователя. При отключении работает базовый TF-IDF поиск."
        )

        # Скрытый блок настройки весов алгоритма
        with st.expander("⚙️ Настройка весов алгоритма", expanded=False):
            w_search = st.slider("Вес текста (w_search)", 0.0, 1.0, 0.5, 0.05)
            w_cf = st.slider("Вес вкуса SVD (w_cf)", 0.0, 1.0, 0.3, 0.05)
            w_mood = st.slider("Вес настроения (w_mood)", 0.0, 1.0, 0.2, 0.05)
            total_w = w_search + w_cf + w_mood
            if total_w > 0:
                st.caption(
                    f"Нормализованные веса: Текст={w_search/total_w:.2f} | Вкус={w_cf/total_w:.2f} | Эмоция={w_mood/total_w:.2f}"
                )

        top_k = st.slider("Количество результатов (Top-K):", min_value=3, max_value=20, value=10)

        st.markdown("---")
        if hasattr(recommender, "metrics") and recommender.metrics:
            st.subheader("📊 Точность SVD (Test)")
            c1, c2 = st.columns(2)
            c1.metric("RMSE", f"{recommender.metrics.get('rmse', 0.887):.4f}")
            c2.metric("MAE", f"{recommender.metrics.get('mae', 0.677):.4f}")

    

    # Центральная поисковая строка
    search_query = st.text_input(
        "🔍 Текстовый поиск фильмов (по ключевым словам, сюжету или жанру):",
        value="",
        placeholder="Например: space travel, detective mystery, mafia crime, romantic love story, apocalypse..."
    )

    # 1. Режим текстового поиска (если введен запрос)
    if search_query.strip():
        with st.spinner(f"Поиск фильмов по запросу «{search_query}»..."):
            search_results = recommender.personalized_search(
                query=search_query,
                user_id=user_id,
                mood=selected_mood,
                use_personalization=use_personalization,
                top_k=top_k,
                weights=(w_search, w_cf, w_mood)
            )

        if search_results.empty:
            st.warning(f"По запросу «{search_query}» ничего не найдено. Попробуйте другие слова (например: space, war, love, detective, alien).")
            return

        if use_personalization:
            st.success(f"🎯 **Персонализированная выдача** для Пользователя #{user_id} (Запрос: «{search_query}»)")
        else:
            st.info(f"🔍 **Базовый поиск без персонализации** (TF-IDF релевантность, Запрос: «{search_query}»)")

        for _, movie in search_results.iterrows():
            genres_list = str(movie["genres"]).split("|")
            genres_html = "".join([f'<span class="genre-badge">{g}</span>' for g in genres_list])

            with st.container():
                col1, col2 = st.columns([3, 2])

                with col1:
                    st.markdown(f'<div class="movie-title">🎬 {movie["title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div style="margin-bottom: 8px;">{genres_html}</div>', unsafe_allow_html=True)
                    st.write(movie["overview"])

                with col2:
                    st.metric(
                        label="🏆 Итоговый скор (Final Score)",
                        value=f"{movie['final_score']:.4f}",
                        help="Сумма взвешенных компонентов: w_search * Search + w_cf * CF + w_mood * Mood"
                    )

                    # Разбивка скора 
                    c_s, c_c, c_m = st.columns(3)
                    with c_s:
                        st.caption("📝 Запрос")
                        st.write(f"**{movie['search_score']:.2f}**")
                        st.progress(float(movie["search_score"]))

                    with c_c:
                        st.caption("👤 Вкус SVD")
                        cf_val = float(movie["cf_score_norm"])
                        st.write(f"**{cf_val:.2f}**" if use_personalization else "*выкл*")
                        st.progress(cf_val if use_personalization else 0.0)

                    with c_m:
                        st.caption("🎭 Эмоция")
                        m_val = float(movie["mood_score"])
                        st.write(f"**{m_val:.2f}**" if selected_mood else "*выкл*")
                        st.progress(m_val if selected_mood else 0.0)

                st.divider()

    # 2. Режим рекомендаций по умолчанию (если поисковая строка пуста)
    else:
        st.info("💡 **Попробуйте поиск:** Введите запрос в строку выше (например, *«space»*, *«detective»*, *«love»*) для проверки персонализации. Либо изучайте персональные рекомендации каталога ниже:")

        with st.spinner("Генерация общих рекомендаций..."):
            recs_df = recommender.recommend(user_id=user_id, mood=selected_mood, n=top_k)

        if recs_df.empty:
            st.warning("К сожалению, не удалось найти подходящих рекомендаций.")
            return

        st.subheader(
            f"🎯 Персональные рекомендации для Пользователя #{user_id}"
            + (f" под настроение: «{selected_mood}»" if selected_mood else "")
        )

        for _, movie in recs_df.iterrows():
            genres_list = str(movie["genres"]).split("|")
            genres_html = "".join([f'<span class="genre-badge">{g}</span>' for g in genres_list])

            with st.container():
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f'<div class="movie-title">🎬 {movie["title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div style="margin-bottom: 8px;">{genres_html}</div>', unsafe_allow_html=True)
                    st.write(movie["overview"])

                with col2:
                    st.metric(
                        label="Итоговый скор",
                        value=f"{movie['final_score']:.3f}",
                        help="Final_Score = SVD_Score * (1 + Emotion_Score)"
                    )
                    ca, cb = st.columns(2)
                    ca.caption(f"⭐ SVD: **{movie['svd_score']:.2f}**")
                    cb.caption(f"🎭 Эмоция: **{movie['emotion_score']:.2f}**")

                st.divider()

    


if __name__ == "__main__":
    main()
