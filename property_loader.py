import pandas as pd
import sqlite3
import logging
import os
from pathlib import Path

logger = logging.getLogger("PropertyLoader")
logger.setLevel(logging.INFO)

def load_properties_to_db(csv_path: str = None, db_path: str = "agent_memory.db"):
    """
    Load properties from CSV into SQLite database.
    Only runs if the properties table doesn't exist.
    
    Args:
        csv_path: Path to the CSV file (default: src/Property_with_Feature_Engineering.csv)
        db_path: Path to the SQLite database (default: agent_memory.db)
    """
    if csv_path is None:
        # Default to CSV in src directory
        csv_path = os.path.join(os.path.dirname(__file__), "Property_with_Feature_Engineering.csv")
    
    # Check if CSV exists
    if not os.path.exists(csv_path):
        logger.error(f"CSV file not found: {csv_path}")
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Connect to database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check if properties table already exists and has data
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='properties'")
    if cursor.fetchone():
        cursor.execute("SELECT COUNT(*) FROM properties")
        count = cursor.fetchone()[0]
        if count > 0:
            logger.info(f"✓ Properties table exists with {count} records, skipping CSV load")
            conn.close()
            return
        else:
            logger.info("Properties table exists but is empty. Reloading...")

    
    logger.info(f"Loading properties from {csv_path}...")
    
    # Read CSV in chunks to handle large file
    chunk_size = 10000
    chunks_loaded = 0
    
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        # Clean column names (remove spaces, lowercase)
        chunk.columns = chunk.columns.str.strip().str.lower().str.replace(' ', '_')
        
        # Write to SQLite
        chunk.to_sql('properties', conn, if_exists='append', index=False)
        chunks_loaded += 1
        logger.info(f"  Loaded chunk {chunks_loaded} ({chunks_loaded * chunk_size} rows)")
    
    # Create indexes for fast searching
    logger.info("Creating indexes...")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_price ON properties(price)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_area_marla ON properties(area_marla)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_area_sqft ON properties(area_sqft)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_city ON properties(city)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_location ON properties(location)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_bedrooms ON properties(bedrooms)")
    
    conn.commit()
    
    # Get total count
    cursor.execute("SELECT COUNT(*) FROM properties")
    total = cursor.fetchone()[0]
    
    logger.info(f"✓ Successfully loaded {total} properties into database")
    logger.info(f"✓ Created indexes on: price, area_marla, area_sqft, city, location, bedrooms")
    
    conn.close()

if __name__ == "__main__":
    # Allow running this script directly to load the database
    logging.basicConfig(level=logging.INFO)
    load_properties_to_db()
