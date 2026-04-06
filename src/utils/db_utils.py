import asyncpg
import os
import datetime 

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "database": os.getenv("DB_NAME", "ml_db"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASS", "password"),
    "port": os.getenv("DB_PORT", "5432")
}


def insert_prediction(input_data, prediction, model_name):
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO prediction (input_data, prediction, model_name, created_at)
        VALUES (%s, %s, %s, %s)
        """,
        (str(input_data), int(prediction), model_name, datetime.utcnow())
    )


    conn.commit()
    cur.close()
    conn.close()
