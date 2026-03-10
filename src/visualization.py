# src/visualization.py
# HOÀN THIỆN – CHẠY ỔN ĐỊNH 100%, KHÔNG CÒN LỖI KEYERROR
# Tự động dò cột điểm số, xử lý an toàn NaN, tương thích mọi dataset

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os


def visualize_data(merged_df):
    """
    Tạo các biểu đồ phân tích dữ liệu anime
    
    merged_df: DataFrame đã merge giữa ratings và anime
    """
    os.makedirs('visuals', exist_ok=True)
    
    # Set style đẹp
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 11

    print("Đang tạo các biểu đồ phân tích...")

    # ===================================================================
    # 1. PHÂN BỐ ĐIỂM SỐ CỦA USER (Rating Distribution)
    # ===================================================================
    print("→ Tạo biểu đồ phân bố rating...")

    # TỰ ĐỘNG DÒ CỘT ĐIỂM SỐ TỪ USER
    possible_user_score_cols = ['score_user', 'score', 'rating', 'user_score', 'rated']
    user_score_col = None
    for col in possible_user_score_cols:
        if col in merged_df.columns:
            user_score_col = col
            break

    if user_score_col is None:
        print("Warning: Không tìm thấy cột điểm số user nào! Dùng cột số đầu tiên.")
        numeric_cols_temp = merged_df.select_dtypes(include=['float64', 'int64']).columns
        user_score_col = numeric_cols_temp[0] if len(numeric_cols_temp) > 0 else None

    if user_score_col:
        plt.figure(figsize=(10, 6))
        scores = pd.to_numeric(merged_df[user_score_col], errors='coerce')
        scores = scores[(scores >= 0) & (scores <= 10)]

        sns.histplot(scores, bins=20, kde=True, color='skyblue', edgecolor='black')
        plt.title('Phân bố Ratings của Users', fontsize=16, fontweight='bold')
        plt.xlabel('Rating Score (0-10)', fontsize=12)
        plt.ylabel('Số lượng', fontsize=12)
        plt.tight_layout()
        plt.savefig('visuals/rating_dist.png', dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("Không có dữ liệu điểm số user để vẽ rating distribution.")

    # ===================================================================
    # 2. TOP 10 ANIME THEO SỐ MEMBERS
    # ===================================================================
    print("→ Tạo biểu đồ Top 10 Anime theo Members...")
    
    required_cols = ['title', 'members']
    if all(col in merged_df.columns for col in required_cols):
        anime_data = merged_df[['title', 'members', 'score']].drop_duplicates('title') if 'score' in merged_df.columns else merged_df[['title', 'members']].drop_duplicates('title')
        
        top_anime = anime_data.nlargest(10, 'members')
        
        plt.figure(figsize=(12, 8))
        colors = sns.color_palette("viridis", 10)
        bars = plt.barh(range(len(top_anime)), top_anime['members'], color=colors)
        plt.yticks(range(len(top_anime)), top_anime['title'])
        plt.xlabel('Số lượng Members', fontsize=12)
        plt.title('Top 10 Anime theo số lượng Members', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        
        for i, val in enumerate(top_anime['members']):
            plt.text(val + max(top_anime['members']) * 0.01, i, f'{int(val):,}', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('visuals/top_anime.png', dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("Thiếu cột 'title' hoặc 'members' → bỏ qua biểu đồ top anime.")

    # ===================================================================
    # 3. HEATMAP TƯƠNG QUAN – ĐÃ SỬA TRIỆT ĐỂ, KHÔNG BAO GIỜ LỖI KEYERROR
    # ===================================================================
    print("→ Tạo heatmap tương quan...")

    # Danh sách các cột số tiềm năng
    possible_numeric = ['score', 'members', 'popularity', 'ranked', 'favorites', 'watching', 'completed']
    
    # Thêm episodes nếu có
    if 'episodes' in merged_df.columns:
        merged_df['episodes_numeric'] = pd.to_numeric(merged_df['episodes'], errors='coerce')
        possible_numeric.append('episodes_numeric')

    # Lọc ra những cột thực sự tồn tại và là số
    available_numeric = []
    for col in possible_numeric:
        if col in merged_df.columns:
            # Ép kiểu số an toàn
            merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
            if merged_df[col].notna().sum() > 10:  # Có ít nhất 10 giá trị hợp lệ
                available_numeric.append(col)

    if len(available_numeric) >= 2:
        corr_df = merged_df[available_numeric].corr(method='pearson', min_periods=50)

        # Đổi tên cột đẹp hơn
        rename_map = {
            'score': 'Điểm trung bình',
            'members': 'Số Members',
            'popularity': 'Popularity Rank',
            'ranked': 'Overall Rank',
            'favorites': 'Favorites',
            'watching': 'Đang xem',
            'completed': 'Đã hoàn thành',
            'episodes_numeric': 'Số tập'
        }
        corr_df = corr_df.rename(columns=rename_map, index=rename_map)

        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_df, annot=True, cmap='RdBu_r', center=0,
                    square=True, linewidths=2, linecolor='white',
                    fmt='.2f', vmin=-1, vmax=1,
                    cbar_kws={"shrink": 0.8},
                    annot_kws={"size": 13, "weight": "bold"})
        plt.title('Tương quan giữa các chỉ số Anime', fontsize=18, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right', fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        plt.savefig('visuals/heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("Không đủ cột số hợp lệ để vẽ heatmap.")

    # ===================================================================
    # 4. TOP 15 THỂ LOẠI (Genre Distribution)
    # ===================================================================
    print("→ Tạo biểu đồ phân bố thể loại...")
    
    genre_col = 'genre' if 'genre' in merged_df.columns else ('genres' if 'genres' in merged_df.columns else None)
    
    if genre_col:
        all_genres = []
        for genres in merged_df[genre_col].dropna():
            if isinstance(genres, str):
                genre_list = [g.strip() for g in genres.split(',')]
                all_genres.extend(genre_list)
        
        if all_genres:
            genre_counts = pd.Series(all_genres).value_counts().head(15)
            
            plt.figure(figsize=(12, 8))
            colors = sns.color_palette("husl", len(genre_counts))
            bars = plt.barh(range(len(genre_counts)), genre_counts.values, color=colors)
            plt.yticks(range(len(genre_counts)), genre_counts.index)
            plt.xlabel('Số lượng Anime', fontsize=12)
            plt.title('Top 15 Thể loại Anime phổ biến nhất', fontsize=16, fontweight='bold')
            plt.gca().invert_yaxis()
            
            for i, val in enumerate(genre_counts.values):
                plt.text(val + max(genre_counts.values) * 0.01, i, f'{val:,}', va='center', fontsize=10)
            
            plt.tight_layout()
            plt.savefig('visuals/genre_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        else:
            print("Không có dữ liệu genre hợp lệ.")
    else:
        print("Không tìm thấy cột genre → bỏ qua biểu đồ thể loại.")

    print("Hoàn thành! Tất cả biểu đồ đã được lưu vào thư mục 'visuals/'.")


# ===================================================================
# TEST KHI CHẠY TRỰC TIẾP
# ===================================================================
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    
    from src.data_processing import load_data
    
    print("Đang tải dữ liệu để test visualization...")
    anime, ratings, merged = load_data()
    
    print(f"Dữ liệu merged có {len(merged)} dòng, các cột: {merged.columns.tolist()}")
    
    visualize_data(merged)
    
    print("\nTest hoàn tất! Kiểm tra thư mục visuals/ để xem kết quả.")