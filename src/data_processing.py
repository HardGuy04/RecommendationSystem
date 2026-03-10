import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import SentenceTransformer

def load_data():
    """
    Load dữ liệu từ anime.csv và rating_complete.csv.
    
    anime.csv columns: uid, title, synopsis, genre, aired, episodes, members, popularity, ranked, score, img_url, link
    rating_complete.csv columns: uid (user), profile, anime_uid, text, score, scores, link
    profiles.csv columns: profile, gender, birthday, favorites_anime, link
    """

    # Load file CSV
    anime = pd.read_csv("data/anime.csv", low_memory=False)
    ratings = pd.read_csv("data/rating_complete.csv", low_memory=False)
    
    print("Anime columns:", anime.columns.tolist())
    print("Ratings columns:", ratings.columns.tolist())
    print(f"Anime shape: {anime.shape}")
    print(f"Ratings shape: {ratings.shape}")
    
    # 1. XỬ LÝ DUPLICATE TRONG ANIME
    # -----------------------------
    # Duplicate theo UID
    anime = anime.drop_duplicates(subset=["uid"], keep="first")

    # Duplicate toàn dòng
    anime = anime.drop_duplicates()

    print("\nAfter removing anime duplicates:", anime.shape)

    # --------------------------------
    # 2. XỬ LÝ DUPLICATE TRONG RATINGS
    # --------------------------------
    # Duplicate toàn dòng
    ratings = ratings.drop_duplicates()

    # Duplicate theo user + anime (giữ rating đầu tiên)
    ratings = ratings.drop_duplicates(subset=["uid", "anime_uid"], keep="first")

    print("After removing rating duplicates:", ratings.shape)


    # Merge ratings với anime
    # ratings có anime_uid, anime có uid
    merged = pd.merge(
        ratings,
        anime,
        left_on="anime_uid",  # anime_uid từ ratings
        right_on="uid",        # uid từ anime
        how="left",
        suffixes=('_user', '_anime')  # tránh trùng tên cột
    )
    
    print(f"Merged shape: {merged.shape}")

    return anime, ratings, merged


def clean_data(anime_df):
    """
    Xử lý dữ liệu anime:
    - loại NaN
    - chuẩn hóa score anime
    - tạo TF-IDF genre + synopsis
    - tạo embeddings synopsis
    
    anime_df columns: uid, title, synopsis, genre, score, members, etc.
    """
    
    df = anime_df.copy()

    # Giữ lại những hàng có genre và synopsis
    print(f"Before cleaning: {len(df)} anime")
    
    df = df[df["genre"].notna()]
    df = df[df["synopsis"].notna()]
    
    print(f"After removing NaN genre/synopsis: {len(df)} anime")

    # Lọc score anime hợp lệ (từ file anime.csv)
    df = df[(df["score"] >= 0) & (df["score"] <= 10)]
    
    print(f"After filtering score: {len(df)} anime")

    # Chuẩn hóa score anime
    scaler = MinMaxScaler()
    df["score_normalized"] = scaler.fit_transform(df[["score"]])

    # TF-IDF vector cho genre + synopsis
    print("Creating TF-IDF vectors...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(
        df["genre"].astype(str) + " " + df["synopsis"].astype(str)
    )
    
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

    # Embeddings synopsis (Semantic Search)
    print("Creating embeddings with SentenceTransformer...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(df["synopsis"].tolist(), show_progress_bar=True)
    df["embeddings"] = list(embeddings)
    
    print(f"Embeddings shape: {embeddings.shape}")

    return df, tfidf_matrix


if __name__ == "__main__":
    # Test nhanh
    anime, ratings, merged = load_data()
    print("\n" + "="*50)
    print("DATA LOADING SUMMARY")
    print("="*50)
    print(f"Anime shape: {anime.shape}")
    print(f"Ratings shape: {ratings.shape}")
    print(f"Merged shape: {merged.shape}")
    
    print("\nAnime columns:", anime.columns.tolist())
    print("Ratings columns:", ratings.columns.tolist())
    
    print("\nFirst few anime:")
    print(anime[['uid', 'title', 'genre', 'score']].head())
    
    print("\nFirst few ratings:")
    print(ratings[['uid', 'anime_uid', 'score']].head())

    print("\n" + "="*50)
    print("CLEANING DATA")
    print("="*50)
    cleaned_df, tfidf_matrix = clean_data(anime)
    print(f"Cleaned data shape: {cleaned_df.shape}")
    print(f"TF-IDF shape: {tfidf_matrix.shape}")