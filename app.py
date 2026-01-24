from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import logging
import os
from contextlib import asynccontextmanager

from memory_manager import MemoryManager

# -------------------------------------------------
# Setup & Configuration
# -------------------------------------------------
logger = logging.getLogger("dashboard_api")
logging.basicConfig(level=logging.INFO)

memory = MemoryManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Dashboard API...")
    # Trigger memory initialization
    await memory._initialize()
    yield
    # Shutdown
    logger.info("Shutting down...")

app = FastAPI(title="Agent Dashboard API", lifespan=lifespan)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------
# Routes
# -------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serve the dashboard HTML file"""
    try:
        # Use absolute path to ensure it works regardless of where the script is run from
        file_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Dashboard file not found. Please check src/dashboard.html</h1>"

@app.get("/api/users")
async def get_users():
    """Get all users"""
    return await memory.get_all_users()

@app.get("/api/users/{user_id}")
async def get_user_details(user_id: str):
    """Get user profile and statistics"""
    user = await memory.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    stats = await memory.get_user_stats(user_id)
    # Combine profile and stats
    return {
        **user,
        "stats": stats
    }

@app.get("/api/users/{user_id}/sessions")
async def get_user_sessions(user_id: str):
    """Get sessions for a user"""
    return await memory.get_user_sessions(user_id)

@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    """Get messages for a session"""
    return await memory.get_session_messages(session_id)

@app.get("/api/properties/search")
async def search_properties(
    budget: float = None,
    area_marla: float = None,
    area_sqft: float = None,
    city: str = None,
    bedrooms: int = None,
    limit: int = 10
):
    """
    Search properties based on criteria.
    
    Query parameters:
    - budget: Maximum price in PKR
    - area_marla: Desired area in marla
    - area_sqft: Desired area in square feet
    - city: City name
    - bedrooms: Number of bedrooms
    - limit: Maximum results (default: 10)
    """
    try:
        results = await memory.search_properties(
            budget=budget,
            area_marla=area_marla,
            area_sqft=area_sqft,
            city=city,
            bedrooms=bedrooms,
            limit=limit
        )
        return {
            "count": len(results),
            "properties": results
        }
    except Exception as e:
        logger.error(f"Error searching properties: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)