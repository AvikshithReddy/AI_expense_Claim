"""
Database initialization script for SQLite testing
Use this for development/testing without PostgreSQL
"""
import os
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Use SQLite for development
SQLITE_DB_PATH = "./expense_db.sqlite"

def init_sqlite_db():
    """Initialize SQLite database for testing"""
    try:
        from sqlalchemy import create_engine
        from database.models import Base
        
        # Create SQLite engine
        db_url = f"sqlite:///{SQLITE_DB_PATH}"
        engine = create_engine(db_url, echo=False)
        
        # Create all tables
        Base.metadata.create_all(bind=engine)
        
        logger.info(f"✅ SQLite database created at: {SQLITE_DB_PATH}")
        logger.info("✅ All tables created successfully")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ Error creating SQLite database: {e}")
        return False

if __name__ == "__main__":
    # Update settings to use SQLite
    os.environ['DATABASE_URL'] = f"sqlite:///{SQLITE_DB_PATH}"
    init_sqlite_db()
