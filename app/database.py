import logging
from sqlalchemy import create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("database")

MYSQL_URL_BASE = "mysql+pymysql://root@localhost:3306"
DB_NAME = "georestore"
MYSQL_DATABASE_URL = f"{MYSQL_URL_BASE}/{DB_NAME}"
SQLITE_DATABASE_URL = "sqlite:///./georestore.db"

engine = None
SessionLocal = None
Base = declarative_base()

try:
    # First, try to connect to MySQL and ensure the database exists
    logger.info("Attempting to connect to MySQL to check/create database...")
    temp_engine = create_engine(
        MYSQL_URL_BASE,
        connect_args={"connect_timeout": 3}
    )
    with temp_engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}"))
        conn.commit()
    temp_engine.dispose()

    # Now, connect to the database
    logger.info(f"Connecting to MySQL database: {DB_NAME}")
    engine = create_engine(MYSQL_DATABASE_URL)
    # Test connection
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info("Successfully connected to MySQL database.")

except Exception as e:
    logger.warning(
        f"Could not connect to MySQL: {str(e)}. "
        "Falling back to local SQLite database."
    )
    # Fallback to SQLite
    engine = create_engine(
        SQLITE_DATABASE_URL,
        connect_args={"check_same_thread": False}
    )
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info("Successfully connected to SQLite database.")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
