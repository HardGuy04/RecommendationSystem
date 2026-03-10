import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1️⃣ TRAIN / TEST SPLIT – STRATIFIED BY USER
# =====================================================
def train_test_split_ratings(ratings_df, test_size=0.2, random_state=42):
    """
    Chia train/test 80-20 THEO USER (stratified split)
    - Mỗi user có ≥2 ratings → chia 80-20 ratings của user đó
    - User có 1 rating → vào train (tránh cold-start)
    → Đảm bảo: mọi user trong test ĐỀU có ít nhất 1 rating trong train
    """
    np.random.seed(random_state)
    
    # Loại bỏ duplicate
    ratings_df = ratings_df.drop_duplicates(subset=["uid", "anime_uid"]).copy()
    
    train_parts = []
    test_parts = []
    
    single_rating_users = 0
    multi_rating_users = 0
    
    for uid, group in ratings_df.groupby("uid"):
        if len(group) == 1:
            # User chỉ có 1 rating → toàn bộ vào train
            train_parts.append(group)
            single_rating_users += 1
        else:
            # User có ≥2 ratings → shuffle và chia 80-20
            group_shuffled = group.sample(frac=1, random_state=random_state)
            split_idx = int(len(group_shuffled) * (1 - test_size))
            
            train_parts.append(group_shuffled.iloc[:split_idx])
            test_parts.append(group_shuffled.iloc[split_idx:])
            multi_rating_users += 1
    
    train_data = pd.concat(train_parts, ignore_index=True)
    test_data = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    
    # Verify: Tất cả users trong test đều có trong train
    train_users = set(train_data["uid"])
    test_users = set(test_data["uid"]) if len(test_data) > 0 else set()
    cold_start_users = test_users - train_users
    
    print("\n📊 THỐNG KÊ SPLIT DATASET")
    print(f"   Tổng ratings        : {len(ratings_df):,}")
    print(f"   Train ratings       : {len(train_data):,} ({len(train_data)/len(ratings_df)*100:.1f}%)")
    print(f"   Test ratings        : {len(test_data):,} ({len(test_data)/len(ratings_df)*100:.1f}%)")
    print(f"   Users có 1 rating   : {single_rating_users:,} (→ train)")
    print(f"   Users có ≥2 ratings : {multi_rating_users:,} (→ split 80-20)")
    print(f"   Users trong train   : {train_data['uid'].nunique():,}")
    print(f"   Users trong test    : {test_data['uid'].nunique() if len(test_data) > 0 else 0:,}")
    print(f"   ✅ Cold-start users  : {len(cold_start_users)} (phải = 0)")
    print(f"   Anime trong train   : {train_data['anime_uid'].nunique():,}")
    print(f"   Anime trong test    : {test_data['anime_uid'].nunique() if len(test_data) > 0 else 0:,}")
    
    return train_data, test_data


# =====================================================
# 2️⃣ USER–ITEM MATRIX
# =====================================================
def build_user_item_matrix_from_data(ratings_data):
    """Build pivot table: users × anime"""
    matrix = ratings_data.pivot_table(
        index="uid",
        columns="anime_uid",
        values="score",
        fill_value=0
    )
    print(f"   Matrix shape: {matrix.shape} (users × anime)")
    return matrix


# =====================================================
# 3️⃣ ITEM SIMILARITY
# =====================================================
def calculate_item_similarity(user_item_matrix):
    """Tính cosine similarity giữa các anime"""
    print("   Đang tính item-item similarity...")
    sim_matrix = cosine_similarity(user_item_matrix.T)
    
    # Thống kê similarity
    avg_sim = sim_matrix[sim_matrix > 0].mean()
    positive_ratio = (sim_matrix > 0).sum() / sim_matrix.size
    print(f"   Avg positive similarity: {avg_sim:.4f}")
    print(f"   Positive similarity ratio: {positive_ratio:.2%}")
    
    return sim_matrix


# =====================================================
# 4️⃣ RMSE / MAE - CẢI TIẾN
# =====================================================
def calculate_rmse_mae(user_item_matrix, item_similarity, test_data):
    """
    Tính RMSE/MAE với chiến lược fallback thông minh:
    1. Weighted average từ similar items (nếu có)
    2. User mean (nếu không có similar items)
    3. Item mean (nếu user chưa rate gì)
    4. Global mean (last resort)
    """
    preds, acts = [], []
    skipped = 0
    
    # Pre-compute fallback values
    global_mean = user_item_matrix[user_item_matrix > 0].mean().mean()
    user_means = user_item_matrix.apply(lambda row: row[row > 0].mean() if (row > 0).any() else global_mean, axis=1)
    item_means = user_item_matrix.apply(lambda col: col[col > 0].mean() if (col > 0).any() else global_mean, axis=0)
    
    print("\n===== BẮT ĐẦU DỰ ĐOÁN RMSE/MAE =====")
    print(f"   Global mean: {global_mean:.4f}")
    
    fallback_stats = {
        "weighted_avg": 0,
        "user_mean": 0,
        "item_mean": 0,
        "global_mean": 0
    }

    for idx, row in test_data.iterrows():
        uid = row["uid"]
        aid = row["anime_uid"]
        actual = row["score"]

        # Skip cold-start (không nên xảy ra với split mới)
        if uid not in user_item_matrix.index or aid not in user_item_matrix.columns:
            skipped += 1
            continue

        user_ratings = user_item_matrix.loc[uid].values
        anime_idx = user_item_matrix.columns.get_loc(aid)
        sims = item_similarity[anime_idx]

        rated_mask = user_ratings > 0
        
        # Strategy 1: Weighted average từ similar items
        if rated_mask.any():
            sim_rated = sims[rated_mask]
            ratings_rated = user_ratings[rated_mask]
            positive_mask = sim_rated > 0
            
            if positive_mask.any():
                # Có similar items → dùng weighted average
                pred = np.sum(sim_rated[positive_mask] * ratings_rated[positive_mask]) / np.sum(sim_rated[positive_mask])
                fallback_stats["weighted_avg"] += 1
            else:
                # Không có similar items → dùng user mean
                pred = user_means[uid]
                fallback_stats["user_mean"] += 1
        else:
            # User chưa rate gì → dùng item mean
            pred = item_means[aid]
            fallback_stats["item_mean"] += 1

        pred = np.clip(pred, 0, 10)

        # Debug: print 50 predictions đầu
        if len(preds) < 50:
            print(f"[PREDICT] user={uid}, anime={aid}, actual={actual:.1f}, predicted={pred:.4f}")

        preds.append(pred)
        acts.append(actual)

    print(f"\n✅ THỐNG KÊ DỰ ĐOÁN:")
    print(f"   Thành công          : {len(preds):,}")
    print(f"   Skip (cold-start)   : {skipped:,}")
    print(f"   Weighted avg        : {fallback_stats['weighted_avg']:,} ({fallback_stats['weighted_avg']/len(preds)*100:.1f}%)")
    print(f"   User mean fallback  : {fallback_stats['user_mean']:,} ({fallback_stats['user_mean']/len(preds)*100:.1f}%)")
    print(f"   Item mean fallback  : {fallback_stats['item_mean']:,} ({fallback_stats['item_mean']/len(preds)*100:.1f}%)")

    if not preds:
        return 0, 0, np.array([]), np.array([])

    preds = np.array(preds)
    acts = np.array(acts)

    rmse = np.sqrt(mean_squared_error(acts, preds))
    mae = mean_absolute_error(acts, preds)

    return rmse, mae, preds, acts


# =====================================================
# 5️⃣ PRECISION / RECALL @ K
# =====================================================
def precision_recall_at_k(user_item_matrix, item_similarity, test_data, train_data, k=10, threshold=7.0):
    """Tính Precision@K và Recall@K"""
    if len(test_data) == 0:
        print(f"   ⚠️  Không có dữ liệu test → Precision@{k}=0, Recall@{k}=0")
        return 0.0, 0.0

    train_seen = train_data.groupby("uid")["anime_uid"].apply(set).to_dict()
    eligible_users = test_data["uid"].unique()
    
    # Chỉ tính cho users có trong matrix
    eligible_users = [u for u in eligible_users if u in user_item_matrix.index]
    
    print(f"   Đang tính Precision/Recall@{k} trên {len(eligible_users):,} users...")

    precisions, recalls = [], []
    valid_users_with_hit = 0

    for uid in eligible_users:
        # Ground truth: anime có score ≥ threshold trong test
        relevant = set(test_data[(test_data["uid"] == uid) & (test_data["score"] >= threshold)]["anime_uid"])
        if not relevant:
            continue

        # Predict scores cho tất cả anime
        ratings = user_item_matrix.loc[uid].values
        scores = item_similarity.dot(ratings)

        # Mask out anime đã xem trong train
        seen = train_seen.get(uid, set())
        for aid in seen:
            if aid in user_item_matrix.columns:
                col_idx = user_item_matrix.columns.get_loc(aid)
                scores[col_idx] = -np.inf

        # Top-K recommendations
        top_k_indices = np.argsort(scores)[-k:]
        top_k_items = set(user_item_matrix.columns[top_k_indices])

        # Hits
        hits = len(top_k_items & relevant)
        if hits > 0:
            valid_users_with_hit += 1

        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    print(f"   ✓ Users có hit: {valid_users_with_hit:,}/{len(eligible_users):,}")

    if not precisions:
        return 0.0, 0.0

    return float(np.mean(precisions)), float(np.mean(recalls))


# =====================================================
# 6️⃣ COVERAGE
# =====================================================
def calculate_coverage(user_item_matrix, item_similarity, anime_df, k=10, n_users=200):
    """Tính catalog coverage: % anime được recommend ít nhất 1 lần"""
    recommended = set()
    users = user_item_matrix.index[:min(n_users, len(user_item_matrix))]

    for uid in users:
        ratings = user_item_matrix.loc[uid].values
        scores = item_similarity.dot(ratings)
        
        # Mask seen items
        scores[ratings > 0] = -np.inf

        top_k = user_item_matrix.columns[np.argsort(scores)[-k:]]
        recommended.update(top_k)

    total_items = anime_df["anime_uid"].nunique() if "anime_uid" in anime_df.columns else user_item_matrix.shape[1]
    coverage = len(recommended) / total_items if total_items > 0 else 0

    return coverage, len(recommended)


# =====================================================
# 7️⃣ VISUALIZATION
# =====================================================
def visualize_evaluation(preds, acts, rmse, mae):
    """Vẽ scatter plot predicted vs actual"""
    os.makedirs("visuals", exist_ok=True)

    plt.figure(figsize=(10, 8))
    plt.scatter(acts, preds, alpha=0.3, color='steelblue', s=20)
    plt.plot([0, 10], [0, 10], "r--", lw=2, label="Perfect prediction")
    
    plt.title(f"Predicted vs Actual Ratings\nRMSE={rmse:.4f}, MAE={mae:.4f}", fontsize=14, fontweight='bold')
    plt.xlabel("Actual Score", fontsize=12)
    plt.ylabel("Predicted Score", fontsize=12)
    plt.xlim(0, 10)
    plt.ylim(0, 10)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig("visuals/prediction_scatter.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: visuals/prediction_scatter.png")


# =====================================================
# 8️⃣ EVALUATE MODEL – HOÀN CHỈNH
# =====================================================
def evaluate_model(train_df, test_df, anime_df):
    """
    Đánh giá mô hình recommender với dữ liệu train/test đã được chia sẵn.
    
    Parameters:
    - train_df: DataFrame ratings dùng để train
    - test_df: DataFrame ratings dùng để test
    - anime_df: DataFrame thông tin anime
    
    Returns:
    - dict chứa các metrics: rmse, mae, precision@k, recall@k, coverage
    """
    print("\n" + "=" * 70)
    print("🚀 BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 70)

    if len(train_df) == 0:
        print("❌ Không có dữ liệu train!")
        return {}

    # 1. Build User-Item Matrix
    print("\n📊 [1/6] Building User-Item Matrix...")
    uim = build_user_item_matrix_from_data(train_df)

    # 2. Calculate Item Similarity
    print("\n🔗 [2/6] Calculating Item-Item Similarity...")
    sim = calculate_item_similarity(uim)

    metrics = {}

    # 3. RMSE & MAE
    if len(test_df) > 0:
        print("\n📏 [3/6] Calculating RMSE & MAE...")
        rmse, mae, preds, acts = calculate_rmse_mae(uim, sim, test_df)
        metrics.update({"rmse": rmse, "mae": mae})
        
        print(f"\n   RMSE: {rmse:.4f}")
        print(f"   MAE : {mae:.4f}")
        
        # 4. Visualization
        if len(preds) > 0:
            print("\n📊 [4/6] Creating visualization...")
            visualize_evaluation(preds, acts, rmse, mae)
    else:
        print("\n⚠️ Không có test data → Skip RMSE/MAE")
        metrics.update({"rmse": 0.0, "mae": 0.0})

    # 5. Precision & Recall @K
    print("\n🎯 [5/6] Calculating Precision & Recall...")
    for k in [5, 10, 20]:
        p, r = precision_recall_at_k(uim, sim, test_df, train_df, k=k, threshold=7.0)
        print(f"   K={k:2d}: Precision={p:.4f}, Recall={r:.4f}")
        metrics[f"precision@{k}"] = p
        metrics[f"recall@{k}"] = r

    # 6. Coverage
    print("\n📦 [6/6] Calculating Coverage...")
    coverage, n_items = calculate_coverage(uim, sim, anime_df, k=10, n_users=200)
    print(f"   Coverage: {coverage:.4f} ({n_items} anime được recommend)")
    metrics["coverage"] = coverage

    # Final summary
    print("\n" + "=" * 70)
    print("✅ ĐÁNH GIÁ HOÀN TẤT")
    print("=" * 70)
    print("\n📊 KẾT QUẢ TỔNG HỢP:")
    print(f"   RMSE            : {metrics.get('rmse', 0):.4f}")
    print(f"   MAE             : {metrics.get('mae', 0):.4f}")
    print(f"   Precision@5     : {metrics.get('precision@5', 0):.4f}")
    print(f"   Recall@5        : {metrics.get('recall@5', 0):.4f}")
    print(f"   Precision@10    : {metrics.get('precision@10', 0):.4f}")
    print(f"   Recall@10       : {metrics.get('recall@10', 0):.4f}")
    print(f"   Precision@20    : {metrics.get('precision@20', 0):.4f}")
    print(f"   Recall@20       : {metrics.get('recall@20', 0):.4f}")
    print(f"   Coverage        : {metrics.get('coverage', 0):.4f}")
    print("=" * 70 + "\n")

    return metrics