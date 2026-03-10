# ===========================
# src/model.py – COLLABORATIVE FILTERING + TƯƠNG THÍCH HOÀN HẢO VỚI APP.PY
# ===========================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "models/user_item_matrix.pkl"
SIM_PATH = "models/item_similarity.pkl"


def train_model(ratings_df):
    """
    Train collaborative filtering model (item-item similarity)
    """
    os.makedirs("models", exist_ok=True)

    # Load model nếu đã có
    if os.path.exists(MODEL_PATH) and os.path.exists(SIM_PATH):
        print("Loading pre-trained CF model...")
        user_item_matrix = joblib.load(MODEL_PATH)
        item_similarity = joblib.load(SIM_PATH)
        return user_item_matrix, item_similarity

    print("Building Collaborative Filtering model đang được xây dựng...")

    # Tạo user-item matrix
    user_item_matrix = ratings_df.pivot_table(
        index='uid',
        columns='anime_uid',
        values='score',
        fill_value=0
    )

    print(f"User-Item Matrix: {user_item_matrix.shape[0]} users × {user_item_matrix.shape[1]} anime")

    # Tính item-item similarity
    print("Đang tính ma trận tương đồng item-item...")
    item_similarity = cosine_similarity(user_item_matrix.T)
    print(f"Item Similarity Matrix: {item_similarity.shape}")

    # Lưu model
    joblib.dump(user_item_matrix, MODEL_PATH)
    joblib.dump(item_similarity, SIM_PATH)
    print("Model đã được lưu!")

    return user_item_matrix, item_similarity


def recommend_for_user(
    user_id,
    user_item_matrix,
    item_similarity,
    cleaned_anime=None,      # THÊM 2 DÒNG NÀY – CHỐNG LỖI
    tfidf_matrix=None,       # DÙ KHÔNG DÙNG CŨNG KHÔNG SAO
    top_k=10,
    anime_df=None            # Tên cũ vẫn dùng được (tương thích ngược)
):
    """
    Gợi ý anime cho user bằng Collaborative Filtering
    → Tương thích 100% với app.py dù có truyền cleaned_anime/tfidf_matrix
    """
    # Nếu truyền anime_df (tên cũ) thì ưu tiên dùng nó
    df = anime_df if anime_df is not None else cleaned_anime

    if df is None:
        raise ValueError("Phải truyền ít nhất một trong hai: cleaned_anime hoặc anime_df")

    # Nếu user chưa có lịch sử → trả anime phổ biến
    if user_id not in user_item_matrix.index:
        print(f"User {user_id} chưa có lịch sử → trả anime phổ biến")
        popular = df.nlargest(top_k, 'members')[['title', 'genre', 'score', 'members']].copy()
        popular.columns = ['Name', 'Genres', 'Score', 'Members']
        return popular.reset_index(drop=True)

    # Lấy rating của user
    try:
        user_ratings = user_item_matrix.loc[user_id].values.reshape(1, -1)
    except KeyError:
        # Trường hợp user không tồn tại trong matrix (lỗi dữ liệu)
        popular = df.nlargest(top_k, 'members')[['title', 'genre', 'score', 'members']].copy()
        popular.columns = ['Name', 'Genres', 'Score', 'Members']
        return popular.reset_index(drop=True)

    # Dự đoán điểm
    predicted_scores = item_similarity.dot(user_ratings.T).flatten()

    # Loại bỏ anime đã xem
    watched = user_item_matrix.loc[user_id] > 0
    predicted_scores[watched.values] = -np.inf

    # Lấy top K
    top_indices = np.argsort(predicted_scores)[-top_k:][::-1]
    top_anime_ids = user_item_matrix.columns[top_indices]

    # Lấy thông tin anime
    recommendations = df[df['uid'].isin(top_anime_ids)].copy()
    recommendations = recommendations[['title', 'genre', 'score', 'members']].copy()
    recommendations.columns = ['Name', 'Genres', 'Score', 'Members']

    # Sắp xếp đúng thứ tự dự đoán
    recommendations['sort_order'] = recommendations['Name'].map(
        {name: idx for idx, name in enumerate(df[df['uid'].isin(top_anime_ids)]['title'])}
    )
    recommendations = recommendations.sort_values(by='sort_order').drop(columns='sort_order')

    return recommendations.reset_index(drop=True)


# ===========================
# TEST
# ===========================
if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from src.data_processing import load_data

    print("Đang tải dữ liệu để test...")
    anime, ratings, merged = load_data()

    print("\nTraining model...")
    user_item_matrix, item_similarity = train_model(ratings)

    print("\nTest gợi ý cho user đầu tiên...")
    test_user = ratings['uid'].iloc[0]
    recs = recommend_for_user(
        user_id=test_user,
        user_item_matrix=user_item_matrix,
        item_similarity=item_similarity,
        cleaned_anime=anime,           # app.py truyền cleaned_anime → vẫn chạy ngon
        tfidf_matrix=None,
        top_k=10
    )
    print(f"\nGợi ý cho user {test_user}:")
    print(recs.head(10))