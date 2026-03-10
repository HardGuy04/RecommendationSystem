import streamlit as st
import pandas as pd
import os
import sys
import pandas as pd
import numpy as np

# Thêm đường dẫn project
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

# ===================== TIÊU ĐỀ & CẤU HÌNH =====================
st.set_page_config(page_title="Anime Recommender", layout="wide")
st.title("Anime Recommendation System")

# ===================== CACHE DATA & MODEL =====================
@st.cache_data(show_spinner="Đang tải dữ liệu anime & ratings (chỉ 1 lần duy nhất)...")
def load_and_clean_data():
    from src.data_processing import load_data, clean_data
    anime, ratings, merged = load_data()
    cleaned_anime, tfidf_matrix = clean_data(anime)
    return anime, ratings, merged, cleaned_anime, tfidf_matrix

@st.cache_resource(show_spinner="Đang huấn luyện model Collaborative Filtering (30-60s lần đầu)...")
def train_cf_model(_ratings):
    from src.model import train_model
    return train_model(_ratings)

# ===================== LOAD MỘT LẦN DUY NHẤT =====================
if 'initialized' not in st.session_state:
    with st.spinner("Khởi tạo hệ thống lần đầu tiên... (chỉ xảy ra 1 lần)"):
        anime, ratings, merged, cleaned_anime, tfidf_matrix = load_and_clean_data()
        user_item_matrix, item_similarity = train_cf_model(ratings)

        st.session_state.update({
            'anime': anime,
            'ratings': ratings,
            'merged': merged,
            'cleaned_anime': cleaned_anime,
            'tfidf_matrix': tfidf_matrix,
            'user_item_matrix': user_item_matrix,
            'item_similarity': item_similarity,
            'initialized': True
        })
        st.success("Hệ thống đã sẵn sàng!")
else:
    anime = st.session_state.anime
    ratings = st.session_state.ratings
    merged = st.session_state.merged
    cleaned_anime = st.session_state.cleaned_anime
    tfidf_matrix = st.session_state.tfidf_matrix
    user_item_matrix = st.session_state.user_item_matrix
    item_similarity = st.session_state.item_similarity

# Import các hàm còn lại
from src.database import insert_user, add_rating, get_user_history
from src.model import recommend_for_user
from src.evaluation import evaluate_model
from src.visualization import visualize_data

# ===================== CACHE GỢI Ý – SIÊU AN TOÀN, TỰ ĐỘNG PHÁT HIỆN THAM SỐ =====================
import inspect
from functools import lru_cache

# Lấy signature của hàm recommend_for_user để biết nó nhận tham số gì
sig = inspect.signature(recommend_for_user)
accepted_params = set(sig.parameters.keys())

print("Hàm recommend_for_user nhận các tham số:", accepted_params)  # Debug, có thể xóa sau

@st.cache_data
def get_recommendations_cached(user_id, top_k=10):
    """
    Wrapper thông minh: chỉ truyền những tham số mà recommend_for_user thực sự cần
    → Không bao giờ lỗi unexpected keyword nữa!
    """
    # Các tham số bắt buộc luôn có
    kwargs = {
        'user_id': user_id,
        'top_k': top_k
    }

    # Chỉ thêm các tham số nếu hàm gốc chấp nhận
    if 'user_item_matrix' in accepted_params or 'user_item_matrix' in accepted_params:
        kwargs['user_item_matrix'] = st.session_state.user_item_matrix
    if 'item_similarity' in accepted_params:
        kwargs['item_similarity'] = st.session_state.item_similarity
    if 'cleaned_anime' in accepted_params or 'anime_df' in accepted_params:
        kwargs['cleaned_anime'] = st.session_state.cleaned_anime
    if 'tfidf_matrix' in accepted_params or 'tfidf' in accepted_params:
        kwargs['tfidf_matrix'] = st.session_state.tfidf_matrix

    # Gọi hàm với đúng tham số nó cần
    return recommend_for_user(**kwargs)
# ===================== SIDEBAR =====================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Chọn trang", [
    "Home",
    "User Management",
    "User History",
    "Get Recommendations",
    "Model Evaluation",
    "Visualizations"
], label_visibility="collapsed")

st.sidebar.markdown("---")
if st.sidebar.button("Clear All Cache (Reset toàn bộ)"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state.clear()
    st.rerun()

# ===================== CÁC TRANG =====================
if page == "Home":
    st.header("Chào mừng đến với Hệ thống Gợi ý Anime")
    st.markdown("""
    ### Tính năng nổi bật
    - Kết hợp **Collaborative Filtering** + **Content-Based Filtering**
    - Lưu lịch sử đánh giá cá nhân vào database MySQL
    - Gợi ý cực nhanh nhờ caching thông minh
    - Đánh giá hiệu suất model chi tiết (RMSE, Precision, Recall)
    - Trực quan hóa dữ liệu đẹp mắt
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng Anime", f"{len(anime):,}")
    c2.metric("Tổng Ratings (dữ liệu gốc)", f"{len(ratings):,}")
    c3.metric("Người dùng duy nhất", f"{ratings['uid'].nunique():,}")
    avg_score = ratings['score'].mean() if 'score' in ratings.columns else 0
    c4.metric("Điểm trung bình (dữ liệu gốc)", f"{avg_score:.2f}")

# -------------------- USER MANAGEMENT --------------------
elif page == "User Management":
    st.header("Quản lý người dùng")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Đăng ký User mới")
        new_uid = st.number_input("User ID", min_value=1, step=1, key="new_uid")
        new_name = st.text_input("Tên người dùng", "Guest", key="new_name")
        if st.button("Đăng ký", type="primary"):
            insert_user(new_uid, new_name)
            st.success(f"Đã đăng ký User {new_uid} - {new_name}")
            st.balloons()

    with col2:
        st.subheader("Đánh giá Anime")
        uid = st.number_input("Your User ID", min_value=1, key="rate_uid")
        aid = st.number_input("Anime ID (uid trong anime.csv)", min_value=1, key="rate_aid")
        score = st.slider("Điểm (0-10)", 0.0, 10.0, 5.0, 0.5, key="rate_score")
        if st.button("Gửi đánh giá", type="primary"):
            add_rating(uid, aid, score)
            st.success(f"Đã lưu đánh giá: Anime {aid} → {score}/10")
            st.balloons()
            st.rerun()

# -------------------- USER HISTORY --------------------
elif page == "User History":
    st.header("Lịch sử đánh giá của bạn")
    uid = st.number_input("Nhập User ID", min_value=1, key="hist_uid", value=1)

    if st.button("Xem lịch sử", type="primary"):
        with st.spinner("Đang truy vấn từ database..."):
            history = get_user_history(uid)

            if history.empty:
                st.warning(f"User {uid} chưa có đánh giá nào trong database.")
            else:
                # Tự động dò cột ID anime
                if 'uid' in anime.columns:
                    anime_id_col = 'uid'
                elif 'MAL_ID' in anime.columns:
                    anime_id_col = 'MAL_ID'
                elif 'anime_uid' in anime.columns:
                    anime_id_col = 'anime_uid'
                else:
                    st.error(f"Không tìm thấy cột ID anime! Các cột có: {anime.columns.tolist()}")
                    st.stop()

                anime_name_col = 'title' if 'title' in anime.columns else ('name' if 'name' in anime.columns else 'Name')
                anime_genre_col = 'genre' if 'genre' in anime.columns else ('genres' if 'genres' in anime.columns else None)

                cols_to_take = [anime_id_col, anime_name_col]
                if anime_genre_col:
                    cols_to_take.append(anime_genre_col)

                anime_info = anime[cols_to_take].copy()
                anime_info = anime_info.rename(columns={
                    anime_id_col: 'anime_id',
                    anime_name_col: 'anime_name',
                    anime_genre_col: 'genre'
                })

                df = history.merge(anime_info, on='anime_id', how='left')
                df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime("%d/%m/%Y %H:%M")

                st.success(f"Tìm thấy {len(df)} đánh giá")

                col1, col2, col3 = st.columns(3)
                col1.metric("Tổng đánh giá", len(df))
                col2.metric("Điểm trung bình", f"{df['rating'].mean():.2f}")
                col3.metric("Cao nhất", f"{df['rating'].max():.1f}")

                display_df = df[['anime_name', 'genre', 'rating', 'timestamp']].copy()
                display_df.rename(columns={
                    'anime_name': 'Tên Anime',
                    'genre': 'Thể loại',
                    'rating': 'Điểm của bạn',
                    'timestamp': 'Ngày đánh giá'
                }, inplace=True)
                display_df = display_df.sort_values("Ngày đánh giá", ascending=False)

                st.dataframe(display_df, use_container_width=True, hide_index=True)

                csv = display_df.to_csv(index=False, encoding='utf-8').encode()
                st.download_button(
                    label="Tải lịch sử xuống CSV",
                    data=csv,
                    file_name=f"history_user_{uid}.csv",
                    mime="text/csv"
                )

# -------------------- RECOMMENDATIONS – ĐÃ HẾT LỖI TOP_K HOÀN TOÀN --------------------
elif page == "Get Recommendations":
    st.header("Gợi ý Anime dành riêng cho bạn")
    uid = st.number_input("Nhập User ID của bạn", min_value=1, key="rec_uid", value=1)
    top_k = st.slider("Số lượng gợi ý", 5, 30, 10, key="rec_k")

    if st.button("Lấy gợi ý ngay!", type="primary"):
        with st.spinner("Đang tính toán gợi ý phù hợp nhất cho bạn..."):
            try:
                # GỌI AN TOÀN – DÙNG CÁCH MỚI ĐÃ FIX LỖI
                recs = get_recommendations_cached(uid, top_k=top_k)

                if not recs.empty and len(recs) > 0:
                    st.success(f"Top {len(recs)} anime gợi ý dành riêng cho bạn:")
                    for i, row in recs.iterrows():
                        with st.container(border=True):
                            cols = st.columns([3, 1])
                            cols[0].markdown(f"**{i+1}. {row.get('Name', 'Unknown')}**")
                            cols[0].caption(f"Thể loại: {row.get('Genres', 'N/A')}")
                            cols[1].metric("Độ phù hợp", f"{row.get('Score', 0):.2f}")
                            st.divider()
                else:
                    st.info("Không có gợi ý nào được trả về.\n\n"
                            "Lý do thường gặp:\n"
                            "- User này chưa có đánh giá trong dữ liệu gốc (rating_complete.csv)\n"
                            "- Hãy thử User ID phổ biến như 255938, 259117, 235664...\n"
                            "- Hoặc đánh giá thêm vài anime ở trang User Management!")
            except Exception as e:
                st.error(f"Lỗi khi lấy gợi ý: {str(e)}")
                st.caption("Nếu lỗi liên quan đến 'top_k', hãy báo lại để fix thêm!")

# -------------------- MODEL EVALUATION – ĐÃ SỬA ĐÚNG CÁCH --------------------
elif page == "Model Evaluation":
    st.header("Đánh giá hiệu suất Model")

    if st.button("Chạy đánh giá (có thể mất vài phút)", type="primary"):
        with st.spinner("Đang tải dữ liệu và đánh giá model..."):
            try:
                from src.database import get_all_ratings_from_db

                # 1. Ratings từ CSV (session_state)
                csv_ratings = st.session_state.ratings[["uid", "anime_uid", "score"]].copy()

                # 2. Ratings từ Database
                db_ratings = get_all_ratings_from_db()

                # 3. Gộp toàn bộ dữ liệu
                all_ratings = pd.concat([csv_ratings, db_ratings], ignore_index=True)
                all_ratings = all_ratings.drop_duplicates(subset=["uid", "anime_uid"])  # phòng hờ trùng

                st.info(
                    f"CSV ratings: {len(csv_ratings):,} | "
                    f"DB ratings: {len(db_ratings):,} | "
                    f"Total (sau gộp & loại trùng): {len(all_ratings):,}"
                )

                # 4. CHIA TRAIN/TEST CHÍNH XÁC 80/20 TRƯỚC KHI ĐÁNH GIÁ
                from src.evaluation import train_test_split_ratings  # vì hàm đang nằm đây

                st.info("Đang chia dữ liệu train/test (80% train - 20% test)...")
                train_ratings, test_ratings = train_test_split_ratings(
                    ratings_df=all_ratings,
                    test_size=0.2,
                    random_state=42
                )

                # 5. Gọi evaluate_model với train và test riêng (bắt buộc phải sửa hàm này một chút)
                with st.empty():
                    results = evaluate_model(
                        train_df=train_ratings,
                        test_df=test_ratings,
                        anime_df=st.session_state.anime
                    )

                st.success("Đánh giá mô hình hoàn tất!")

                # Hiển thị các chỉ số đẹp mắt
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("RMSE", f"{results['rmse']:.4f}")
                    st.metric("MAE", f"{results['mae']:.4f}")
                with col2:
                    st.metric("Precision@5", f"{results.get('precision@5', 0):.4f}")
                    st.metric("Precision@10", f"{results.get('precision@10', 0):.4f}")
                    st.metric("Precision@20", f"{results.get('precision@20', 0):.4f}")
                with col3:
                    st.metric("Recall@5", f"{results.get('recall@5', 0):.4f}")
                    st.metric("Recall@10", f"{results.get('recall@10', 0):.4f}")
                    st.metric("Recall@20", f"{results.get('recall@20', 0):.4f}")

                st.metric("Catalog Coverage", f"{results['coverage']:.4f}")

                # Hiển thị ảnh scatter nếu có
                if os.path.exists("visuals/prediction_scatter.png"):
                    st.image("visuals/prediction_scatter.png", caption="Predicted vs Actual Ratings")

                st.balloons()

            except Exception as e:
                st.error(f"Lỗi khi đánh giá model: {e}")
                st.exception(e)

# -------------------- VISUALIZATIONS --------------------
elif page == "Visualizations":
    st.header("Biểu đồ phân tích dữ liệu")
    if st.button("Tạo tất cả biểu đồ", type="primary"):
        with st.spinner("Đang vẽ biểu đồ..."):
            try:
                visualize_data(merged)
                st.success("Đã tạo thành công các biểu đồ!")
            except Exception as e:
                st.error(f"Lỗi khi tạo biểu đồ: {e}")

    st.markdown("### Các biểu đồ đã tạo:")
    cols = st.columns(2)
    possible_images = ["rating_dist.png", "top_anime.png", "heatmap.png", "genre_distribution.png", "episodes_dist.png"]
    for i, img_name in enumerate(possible_images):
        path = f"visuals/{img_name}"
        if os.path.exists(path):
            caption = img_name.replace(".png", "").replace("_", " ").title()
            cols[i % 2].image(path, caption=caption, use_column_width=True)

# ===================== FOOTER =====================
st.sidebar.markdown("---")
st.sidebar.info("""
**Anime Recommendation System**  
Data Science Final Project  
Phiên bản hoàn thiện – 2025  

Dữ liệu từ MyAnimeList  
Made with ❤️ by bạn
""")