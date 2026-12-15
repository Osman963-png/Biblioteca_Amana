import os
os.environ["PGCLIENTENCODING"] = "WIN1252"

import psycopg2
from dotenv import load_dotenv

load_dotenv()

try:
    conn = psycopg2.connect(
        host=os.getenv("POSTGRESQL_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRESQL_PORT", "5432")),
        user=os.getenv("POSTGRESQL_USER", "postgres"),
        password=os.getenv("POSTGRESQL_PASSWORD", ""),
        dbname=os.getenv("POSTGRESQL_DATABASE", "Biblioteca_Amana"),
    )
    print("CONECTOU OK!")
    conn.close()
except Exception as e:
    print("ERRO:", repr(e))
