import mysql.connector
from mysql.connector import Error
import pandas as pd

# ======================
# CREATE DATABASE
# ======================
def create_database():
    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            user='root',
            password='trung2004'
        )
        if connection.is_connected():
            cursor = connection.cursor()
            cursor.execute("CREATE DATABASE IF NOT EXISTS anime_recommendation")
            print("Database 'anime_recommendation' created or already exists.")
    except Error as e:
        print(f"Error creating database: {e}")
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# ======================
# CREATE TABLES
# ======================
def create_tables():
    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='anime_recommendation',
            user='root',
            password='trung2004'
        )
        if connection.is_connected():
            cursor = connection.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id INT PRIMARY KEY,
                    username VARCHAR(255)
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT,
                    anime_id INT,
                    rating FLOAT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
                    UNIQUE KEY unique_user_anime (user_id, anime_id)  -- Tránh trùng đánh giá
                )
            """)

            print("Tables created or already exist.")
    except Error as e:
        print(f"Error creating tables: {e}")
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# ======================
# INSERT USER
# ======================
def insert_user(user_id, username):
    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='anime_recommendation',
            user='root',
            password='trung2004'
        )
        cursor = connection.cursor()
        cursor.execute(
            "INSERT IGNORE INTO users (user_id, username) VALUES (%s, %s)",
            (user_id, username)
        )
        connection.commit()
    except Error as e:
        print(f"Error inserting user: {e}")
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# ======================
# ADD RATING (cập nhật nếu đã đánh giá trước đó)
# ======================
def add_rating(user_id, anime_id, rating):
    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='anime_recommendation',
            user='root',
            password='trung2004'
        )
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO user_history (user_id, anime_id, rating) 
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE rating = VALUES(rating), timestamp = CURRENT_TIMESTAMP
        """, (user_id, anime_id, rating))
        connection.commit()
    except Error as e:
        print(f"Error adding rating: {e}")
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# ======================
# GET USER HISTORY
# ======================
def get_user_history(user_id):
    connection = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='anime_recommendation',
            user='root',
            password='trung2004'
        )
        query = "SELECT user_id, anime_id, rating, timestamp FROM user_history WHERE user_id = %s ORDER BY timestamp DESC"
        df = pd.read_sql(query, con=connection, params=(user_id,))
        return df
    except Error as e:
        print(f"Error fetching history: {e}")
        return pd.DataFrame()
    finally:
        if connection and connection.is_connected():
            connection.close()

def get_all_ratings_from_db():
    """
    🔥 Lấy TẤT CẢ ratings từ database
    
    Trả về DataFrame với cột: uid, anime_uid, score
    (Tương thích với rating_complete.csv)
    """
    connection = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='anime_recommendation',
            user='root',
            password='trung2004'
        )
        
        query = """
            SELECT 
                user_id as uid,
                anime_id as anime_uid,
                rating as score
            FROM user_history
        """
        
        df = pd.read_sql(query, con=connection)
        return df
        
    except Error as e:
        print(f"Error getting all ratings: {e}")
        return pd.DataFrame()
    finally:
        if connection and connection.is_connected():
            connection.close()
# ======================
# RUN INIT
# ======================
create_database()
create_tables()