# Anime Recommendation System

## Overview
Dự án xây dựng hệ thống gợi ý anime dựa trên dataset từ Kaggle. Hỗ trợ collaborative filtering, content-based, và các tính năng nâng cao như embeddings, real-time updates, lưu history, context-aware.

## Setup
1. Tải dataset từ https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020 và đặt vào data/.
2. pip install -r requirements.txt
3. Chạy python src/app.py để khởi động app.

## Features
- Làm sạch dữ liệu: Missing, duplicates, outliers, TF-IDF.
- Trực quan: Histogram ratings, bar top anime, heatmap.
- Models: SVD, Cosine Similarity với BERT embeddings.
- Đánh giá: RMSE, MAE, Precision@K=10, Recall@K=10.
- Nâng cao: Embeddings, real-time recs, lưu history MySQL, context-aware (genre preference từ history).