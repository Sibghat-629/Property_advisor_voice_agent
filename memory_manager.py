import aiosqlite
import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional
from datetime import datetime

logger = logging.getLogger("MemoryManager")
logger.setLevel(logging.INFO)

class MemoryManager:
    def __init__(self, db_path: str = None):
        if db_path is None:
            # Get absolute path to project root (one level up from src)
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.db_path = os.path.join(base_dir, "agent_memory.db")
        else:
            self.db_path = db_path
        
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def _initialize(self):
        async with self._init_lock:
            if self._initialized:
                return
            async with aiosqlite.connect(self.db_path) as db:
                # Enable WAL mode for better concurrency (Agent writing + API reading)
                await db.execute("PRAGMA journal_mode=WAL")
                
                # Users table - stores user profiles
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        name TEXT,
                        city TEXT,
                        budget TEXT,
                        created_at REAL,
                        updated_at REAL
                    )
                """)
                
                # Sessions table - each connection creates a session
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT,
                        created_at REAL,
                        ended_at REAL,
                        duration INTEGER,
                        FOREIGN KEY(user_id) REFERENCES users(user_id)
                    )
                """)
                
                # Messages table - stores all conversations
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER,
                        user_id TEXT,
                        role TEXT,
                        content TEXT,
                        timestamp REAL,
                        FOREIGN KEY(session_id) REFERENCES sessions(session_id),
                        FOREIGN KEY(user_id) REFERENCES users(user_id)
                    )
                """)
                
                # Create indexes for faster queries
                await db.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON users(user_id)")
                await db.execute("CREATE INDEX IF NOT EXISTS idx_session_user ON sessions(user_id)")
                await db.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
                await db.execute("CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id)")
                
                await db.commit()
            self._initialized = True
            logger.info("SQLite MemoryManager initialized with full persistence support")

    # ============== USER MANAGEMENT ==============
    
    async def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve user profile by ID"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT user_id, name, city, budget, created_at FROM users WHERE user_id = ?", 
                (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    return {
                        "user_id": row[0], 
                        "name": row[1], 
                        "city": row[2],
                        "budget": row[3],
                        "created_at": row[4]
                    }
        return None

    async def find_user_by_details(self, name: str, city: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Find user by name AND optional city (case-insensitive)"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            if city:
                query = """
                    SELECT user_id, name, city, budget, created_at 
                    FROM users 
                    WHERE LOWER(name) LIKE LOWER(?) AND LOWER(city) = LOWER(?)
                """
                params = (f"%{name}%", city)
            else:
                # Search by name only (get the most recently updated one if duplicates?)
                query = """
                    SELECT user_id, name, city, budget, created_at 
                    FROM users 
                    WHERE LOWER(name) LIKE LOWER(?)
                    ORDER BY updated_at DESC
                    LIMIT 1
                """
                params = (f"%{name}%",)
                
            async with db.execute(query, params) as cursor:
                row = await cursor.fetchone()
                if row:
                    return {
                        "user_id": row[0], 
                        "name": row[1], 
                        "city": row[2],
                        "budget": row[3],
                        "created_at": row[4]
                    }
        return None

    async def create_or_update_user(self, user_id: str, data: Dict[str, Any]):
        """Create or update user profile"""
        await self._initialize()
        name = data.get("name")
        city = data.get("city")
        budget = data.get("budget")
        updated_at = time.time()
        
        async with aiosqlite.connect(self.db_path) as db:
            # Check if user exists
            async with db.execute("SELECT user_id FROM users WHERE user_id = ?", (user_id,)) as cursor:
                exists = await cursor.fetchone()
            
            if exists:
                # Update existing user
                await db.execute("""
                    UPDATE users 
                    SET name = COALESCE(?, name),
                        city = COALESCE(?, city),
                        budget = COALESCE(?, budget),
                        updated_at = ?
                    WHERE user_id = ?
                """, (name, city, budget, updated_at, user_id))
            else:
                # Create new user
                created_at = time.time()
                await db.execute("""
                    INSERT INTO users(user_id, name, city, budget, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (user_id, name, city, budget, created_at, updated_at))
            
            await db.commit()
        logger.info(f"User {user_id} saved: {name} from {city}, budget: {budget}")

    async def get_all_users(self) -> List[Dict[str, Any]]:
        """Get all users in database"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT user_id, name, city, budget, created_at FROM users ORDER BY updated_at DESC"
            ) as cursor:
                rows = await cursor.fetchall()
        return [
            {
                "user_id": r[0], 
                "name": r[1], 
                "city": r[2],
                "budget": r[3],
                "created_at": r[4]
            } 
            for r in rows
        ]

    async def merge_user_history(self, from_user_id: str, to_user_id: str):
        """Merge history from an old user ID to a new one (Identity Resolution)"""
        await self._initialize()
        if from_user_id == to_user_id:
            return

        async with aiosqlite.connect(self.db_path) as db:
            # 1. Update Sessions
            await db.execute("UPDATE sessions SET user_id = ? WHERE user_id = ?", (to_user_id, from_user_id))
            
            # 2. Update Messages
            await db.execute("UPDATE messages SET user_id = ? WHERE user_id = ?", (to_user_id, from_user_id))
            
            # 3. Copy Profile Data if missing in new
            # Get old profile
            async with db.execute("SELECT name, city, budget FROM users WHERE user_id = ?", (from_user_id,)) as cursor:
                old_profile = await cursor.fetchone()
            
            if old_profile:
                # Update new profile with old data if new profile has missing fields
                await db.execute("""
                    UPDATE users 
                    SET name = COALESCE(name, ?),
                        city = COALESCE(city, ?),
                        budget = COALESCE(budget, ?)
                    WHERE user_id = ?
                """, (old_profile[0], old_profile[1], old_profile[2], to_user_id))

            # 4. Delete old user record (optional, but keeps DB clean)
            await db.execute("DELETE FROM users WHERE user_id = ?", (from_user_id,))
            
            await db.commit()
            logger.info(f"✓ Merged user {from_user_id} into {to_user_id}")

    # ============== SESSION MANAGEMENT ==============

    async def create_session(self, user_id: str) -> str:
        """Create new session (called on every connection)"""
        await self._initialize()
        created_at = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "INSERT INTO sessions(user_id, created_at) VALUES (?, ?)",
                (user_id, created_at)
            )
            await db.commit()
            session_id = cursor.lastrowid
        logger.info(f"Session {session_id} created for user {user_id}")
        return str(session_id)

    async def end_session(self, session_id: str):
        """End session when user disconnects"""
        await self._initialize()
        ended_at = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            # Get session start time
            async with db.execute(
                "SELECT created_at FROM sessions WHERE session_id = ?",
                (session_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    duration = int(ended_at - row[0])
                    await db.execute(
                        "UPDATE sessions SET ended_at = ?, duration = ? WHERE session_id = ?",
                        (ended_at, duration, session_id)
                    )
                    await db.commit()
                    logger.info(f"Session {session_id} ended. Duration: {duration}s")

    async def relink_session(self, session_id: str, new_user_id: str):
        """Link an existing session and all its messages to a new user ID"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            # Update session
            await db.execute("UPDATE sessions SET user_id = ? WHERE session_id = ?", (new_user_id, session_id))
            # Update messages in this session
            await db.execute("UPDATE messages SET user_id = ? WHERE session_id = ?", (new_user_id, session_id))
            await db.commit()
            logger.info(f"✓ Session {session_id} relinked to user {new_user_id}")

    async def get_user_sessions(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get all sessions for a user"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            query = """
                SELECT session_id, created_at, ended_at, duration 
                FROM sessions 
                WHERE user_id = ? 
                ORDER BY created_at DESC 
                LIMIT ?
            """
            async with db.execute(query, (user_id, limit)) as cursor:
                rows = await cursor.fetchall()
        return [
            {
                "session_id": r[0], 
                "created_at": r[1], 
                "ended_at": r[2],
                "duration": r[3]
            } 
            for r in rows
        ]

    # ============== MESSAGE MANAGEMENT ==============

    async def add_message(self, session_id: str, role: str, content: str, user_id: Optional[str] = None):
        """Add message to database"""
        await self._initialize()
        timestamp = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO messages(session_id, user_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                (session_id, user_id, role, content, timestamp)
            )
            await db.commit()

    async def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all messages from a specific session"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            query = """
                SELECT role, content, timestamp 
                FROM messages 
                WHERE session_id = ? 
                ORDER BY timestamp ASC
            """
            async with db.execute(query, (session_id,)) as cursor:
                rows = await cursor.fetchall()
        return [
            {
                "role": r[0], 
                "content": r[1], 
                "timestamp": r[2]
            } 
            for r in rows
        ]

    async def get_all_user_messages(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get all messages from a user across all sessions"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            query = """
                SELECT m.role, m.content, m.timestamp, m.session_id
                FROM messages m
                JOIN sessions s ON m.session_id = s.session_id
                WHERE s.user_id = ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """
            async with db.execute(query, (user_id, limit)) as cursor:
                rows = await cursor.fetchall()
        
        # Reverse to get chronological order
        return [
            {
                "role": r[0], 
                "content": r[1], 
                "timestamp": r[2],
                "session_id": r[3]
            } 
            for r in reversed(list(rows))
        ]

    async def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Get statistics for a user"""
        await self._initialize()
        async with aiosqlite.connect(self.db_path) as db:
            # Total sessions
            async with db.execute(
                "SELECT COUNT(*) FROM sessions WHERE user_id = ?",
                (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
                total_sessions = row[0] if row else 0
            
            # Total messages
            async with db.execute(
                """SELECT COUNT(*) FROM messages m 
                   JOIN sessions s ON m.session_id = s.session_id 
                   WHERE s.user_id = ?""",
                (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
                total_messages = row[0] if row else 0
            
            # Total duration
            async with db.execute(
                "SELECT COALESCE(SUM(duration), 0) FROM sessions WHERE user_id = ?",
                (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
                total_duration = row[0] if row else 0
            
            # User info
            user = await self.get_user(user_id)
        
        return {
            "user_id": user_id,
            "name": user["name"] if user else "Unknown",
            "city": user["city"] if user else "Unknown",
            "budget": user["budget"] if user else "Unknown",
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "total_duration_seconds": total_duration,
            "total_duration_minutes": round(total_duration / 60, 2)
        }

    # ============== PROPERTY SEARCH ==============
    
    async def search_properties(
        self, 
        budget: Optional[float] = None, 
        area_marla: Optional[float] = None,
        area_sqft: Optional[float] = None,
        city: Optional[str] = None,
        bedrooms: Optional[int] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search properties based on user criteria.
        
        Args:
            budget: Maximum price (will search ±20% range)
            area_marla: Desired area in marla (will search ±20% range)
            area_sqft: Desired area in sqft (will search ±20% range)
            city: City name (exact match, case-insensitive)
            bedrooms: Number of bedrooms (exact match)
            limit: Maximum number of results to return
            
        Returns:
            List of matching properties
        """
        await self._initialize()
        
        # Load properties into database if not already loaded
        try:
            from property_loader import load_properties_to_db
        except ImportError:
            # Try relative import if running as a module
            try:
                from .property_loader import load_properties_to_db
            except ImportError:
                # If both fail, try importing from src
                import sys
                import os
                sys.path.insert(0, os.path.dirname(__file__))
                from property_loader import load_properties_to_db
        
        try:
            load_properties_to_db(db_path=self.db_path)
        except Exception as e:
            logger.error(f"Error loading properties: {e}")

        
        # Build dynamic query based on provided criteria
        conditions = []
        params = []
        
        if budget is not None:
            # Search within ±20% of budget
            min_price = budget * 0.8
            max_price = budget * 1.2
            conditions.append("price BETWEEN ? AND ?")
            params.extend([min_price, max_price])
        
        if area_marla is not None:
            # Search within ±20% of area
            min_area = area_marla * 0.8
            max_area = area_marla * 1.2
            conditions.append("area_marla BETWEEN ? AND ?")
            params.extend([min_area, max_area])
        
        if area_sqft is not None:
            # Search within ±20% of area
            min_area = area_sqft * 0.8
            max_area = area_sqft * 1.2
            conditions.append("area_sqft BETWEEN ? AND ?")
            params.extend([min_area, max_area])
        
        if city is not None:
            conditions.append("LOWER(city) = LOWER(?)")
            params.append(city)
        
        if bedrooms is not None:
            conditions.append("bedrooms = ?")
            params.append(bedrooms)
        
        # If no conditions, return empty (avoid returning entire database)
        if not conditions:
            logger.warning("No search criteria provided")
            return []
        
        # Build query
        where_clause = " AND ".join(conditions)
        query = f"""
            SELECT 
                property_id, location, city, province_name, locality,
                property_type, price, area, area_marla, area_sqft,
                bedrooms, baths, purpose, page_url, agency, agent
            FROM properties
            WHERE {where_clause}
            ORDER BY price ASC
            LIMIT ?
        """
        params.append(limit)
        
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(query, params) as cursor:
                rows = await cursor.fetchall()
        
        results = [
            {
                "property_id": r[0],
                "location": r[1],
                "city": r[2],
                "province": r[3],
                "locality": r[4],
                "type": r[5],
                "price": r[6],
                "area": r[7],
                "area_marla": r[8],
                "area_sqft": r[9],
                "bedrooms": r[10],
                "baths": r[11],
                "purpose": r[12],
                "url": r[13],
                "agency": r[14],
                "agent": r[15]
            }
            for r in rows
        ]
        
        logger.info(f"Found {len(results)} properties matching criteria")
        return results
