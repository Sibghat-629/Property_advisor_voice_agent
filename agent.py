import asyncio
import logging
import re
import os
import aiosqlite
from typing import Optional
from dotenv import load_dotenv
load_dotenv()
from livekit.agents import (
    JobContext,
    JobProcess,
    cli,
    llm,
    WorkerOptions,
)
from livekit.agents.voice import Agent as VoicePipelineAgent, ConversationItemAddedEvent, AgentSession, FunctionToolsExecutedEvent  # type: ignore
from livekit.plugins import silero, deepgram, openai
from memory_manager import MemoryManager

# Setup logger
logger = logging.getLogger("agent")
logger.setLevel(logging.INFO)

class HistoricalChatMessage(llm.ChatMessage):
    """Message loaded from history, should not be re-saved"""
    pass


# -------------------------------------------------
# Custom Agent for Persistence (fixes AttributeError)
# -------------------------------------------------
class PropertyAgent(VoicePipelineAgent):
    def __init__(self, *args, memory: MemoryManager = None, user_id: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory = memory
        self.user_id = user_id
        self.session_id = None
        self._identity_merged = False

    async def on_enter(self, *args, **kwargs) -> None:
        # Register event listener when the agent starts
        # assistant.session is available here
        self.session.on("conversation_item_added", self._on_item_added)
        self.session.on("function_tools_executed", self._on_tools_executed)
        await super().on_enter(*args, **kwargs)

    def _on_tools_executed(self, event: FunctionToolsExecutedEvent):
        # Dispatch async task to handle the tool execution persistence
        asyncio.create_task(self._process_tools(event))

    async def _process_tools(self, event: FunctionToolsExecutedEvent):
        try:
            for call, output in event.zipped():
                if call:
                    logger.info(f"💾 Persisting Tool Call: {call.name}")
                    call_text = f"[Calling tool: {call.name}({call.arguments})]"
                    await self.memory.add_message(self.session_id, "assistant", call_text, self.user_id)
                
                if output:
                    logger.info(f"💾 Persisting Tool Output: {output.name}")
                    # Remove any accidental bolding from output if it exists (though we try to avoid it at source)
                    clean_output = output.output.replace("**", "")
                    output_text = f"[Tool Result: {clean_output}]"
                    await self.memory.add_message(self.session_id, "tool", output_text, self.user_id)
        except Exception as e:
            logger.error(f"Error persisting tools: {e}")

    def _on_item_added(self, event: ConversationItemAddedEvent):
        # Dispatch async task to handle the event
        asyncio.create_task(self._process_item(event))

    async def _process_item(self, event: ConversationItemAddedEvent):
        item = event.item
        
        # No longer handling FunctionCall/FunctionCallOutput here as they are handled by _on_tools_executed
        # to ensure they are saved together and accurately.

        # Only process ChatMessages (skip simple strings or other types if any)
        if not isinstance(item, llm.ChatMessage):
            return
            
        # Skip history messages
        if isinstance(item, HistoricalChatMessage):
            return
            
        text = item.text_content or ""
        
        # --- FIX: Removed direct access to item.tool_calls which caused AttributeError ---
        # Tool calls are now handled as separate item types above.
        
        # If still no text, return
        if not text: return

        if self.session_id is None:
             logger.warning("Session ID not set for PropertyAgent, cannot save message.")
             return

        try:
            if item.role == "user":
                 text = text.strip()
                 logger.info(f"💾 Saving User: {text[:50]}...")
                 await self.memory.add_message(self.session_id, "user", text, self.user_id)
                 
                 # Extraction logic
                 logger.info(f"DEBUG: Analyzing text for entities: '{text}'")
                 name_patterns = [
                    r"(?:i am|i'm|im)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)*)",  # Captures "I am Muhammad Ali Khan"
                    r"(?:my name is|call me|this is)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)*)",
                    r"name\s+is\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)*)"
                 ]
                 name_match = None
                 for pattern in name_patterns:
                     match = re.search(pattern, text.lower())
                     if match:
                         name_match = match
                         break
                 
                 city_match = re.search(r"(?:from|in|looking in|at|for)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)", text.lower())
                 budget_match = re.search(r"(?:budget(?:\s+is)?|up to|around|spending)\s+([0-9]+(?:\s*(?:crore|lakh|m|k))?)", text.lower())
                 
                 update_data = {}
                 if name_match and not self._identity_merged: 
                     new_name = name_match.group(1).title()
                     update_data["name"] = new_name
                     
                     # --- IDENTITY MERGE LOGIC ---
                     # Check if this user exists from a previous session (different ID)
                     existing_user = await self.memory.find_user_by_details(new_name, city=None)
                     
                     if existing_user and existing_user["user_id"] != self.user_id:
                         old_id = existing_user["user_id"]
                         logger.info(f"🔄 Found existing record for {new_name} (ID: {old_id}). Merging into current ID: {self.user_id}")
                         await self.memory.merge_user_history(old_id, self.user_id)
                         self._identity_merged = True
                         
                         # --- INSTANT CONTEXT INJECTION ---
                         # Fetch the now-combined history
                         full_history = await self.memory.get_all_user_messages(self.user_id, limit=50)
                         
                         # Get current message contents to avoid duplicates
                         current_contents = {m.content for m in self.chat_ctx.messages if m.content}
                         
                         # Collect messages to inject (in chronological order)
                         messages_to_inject = []
                         for msg in full_history:
                             content = msg["content"]
                             if content and content not in current_contents:
                                 hist_msg = HistoricalChatMessage(
                                     role=msg["role"],
                                     content=content,
                                 )
                                 messages_to_inject.append(hist_msg)
                                 current_contents.add(content)
                         
                         # Insert all at once after system prompt (index 1) in correct order
                         if messages_to_inject:
                             for i, msg in enumerate(messages_to_inject):
                                 self.chat_ctx.messages.insert(1 + i, msg)
                             
                             logger.info(f"✓ Injected {len(messages_to_inject)} old messages into active context")
                             # Notify LLM internally without adding to context indefinitely
                             sys_msg = llm.ChatMessage(
                                 role="system",
                                 content=f"SYSTEM UPDATE: User identity matched as {new_name}. Past history retrieved. You now remember seeking {existing_user.get('city', 'different cities')} with a budget of {existing_user.get('budget', 'various ranges')}."
                             )
                             self.chat_ctx.messages.insert(1 + len(messages_to_inject), sys_msg)
                         # ---------------------------------
                     # -----------------------------

                 if city_match: update_data["city"] = city_match.group(1).title()
                 if budget_match: update_data["budget"] = budget_match.group(1).upper()
                 
                 if update_data:
                     await self.memory.create_or_update_user(self.user_id, update_data)
                     logger.info(f"✓ Profile Auto-Updated: {update_data}")


            elif item.role == "assistant":
                 logger.info(f"💾 Saving Assistant: {text[:50]}...")
                 await self.memory.add_message(self.session_id, "assistant", text, self.user_id)

            elif item.role == "tool":
                 # Save tool outputs
                 logger.info(f"💾 Saving Tool Result: {text[:50]}...")
                 # Prefix to make it clear this is a tool output in history
                 formatted_text = f"[Tool Result: {text}]"
                 await self.memory.add_message(self.session_id, "tool", formatted_text, self.user_id)

        except aiosqlite.Error as db_err:
            logger.error(f"❌ Database error while saving message: {db_err}")
            logger.error(f"   Session ID: {self.session_id}, User ID: {self.user_id}")
        except ConnectionError as conn_err:
            logger.error(f"❌ Connection error: {conn_err}")
        except Exception as e:
            logger.error(f"❌ Unexpected error saving message: {type(e).__name__}: {e}")
            import traceback
            logger.error(traceback.format_exc())

    @llm.function_tool(description="Search for properties in the database based on user criteria.")
    async def search_properties_tool(
        self,
        budget: Optional[float] = None,
        area_marla: Optional[float] = None,
        area_sqft: Optional[float] = None,
        city: Optional[str] = None,
        bedrooms: Optional[int] = None
    ) -> str:
        """
        Search for properties in the database based on user criteria.
        
        Args:
            budget: Maximum price in PKR (e.g., 5000000 for 50 lakh)
            area_marla: Desired area in marla (e.g., 10)
            area_sqft: Desired area in square feet (e.g., 2250)
            city: City name (e.g., "Lahore", "Karachi")
            bedrooms: Number of bedrooms (e.g., 3)
        """
        try:
            logger.info(f"🔍 Searching properties: budget={budget}, area_marla={area_marla}, city={city}, bedrooms={bedrooms}")
            
            results = await self.memory.search_properties(
                budget=budget,
                area_marla=area_marla,
                area_sqft=area_sqft,
                city=city,
                bedrooms=bedrooms,
                limit=5
            )
            
            if not results:
                return "I couldn't find any premium properties matching those exact specifications at the moment. Would you like to explore similar options in nearby localities?"
            
            # Format results for the LLM with a premium, clean look (EXTREMELY PLAIN TEXT - NO BOLDING)
            response = f"I've curated the following Top {len(results)} Property Matches for you:\n\n"
            for i, prop in enumerate(results, 1):
                price_lakh = prop['price'] / 100000 if prop['price'] else 0
                price_str = f"{price_lakh:.1f} Lakh PKR" if price_lakh < 100 else f"{price_lakh/100:.2f} Crore PKR"
                
                # Using plain headers without symbols that might look like markdown symbols
                response += f"{i}. {prop['type']} - {prop['locality']}, {prop['city']}\n"
                response += f"- Value: {price_str}\n"
                response += f"- Dimension: {prop['area_marla']} Marla ({prop['area_sqft']} sqft)\n"
                response += f"- Specifications: {prop['bedrooms']} Bed | {prop['baths']} Bath\n"
                response += f"- Community: Located in a prime block of {prop['location']}\n\n"
            
            response += "---\nDetailed brochures and virtual tours for these listings are available on your dashboard."
            return response
        except Exception as e:
            logger.error(f"Error searching properties: {e}")
            return f"Sorry, I encountered an error while searching properties: {str(e)}"



# -------------------------------------------------
# Prewarm (VAD)
# -------------------------------------------------
def prewarm(proc: JobProcess):
    """Preload VAD model for faster startup"""
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("✓ VAD model loaded successfully")

# -------------------------------------------------
# Main Entrypoint
# -------------------------------------------------
async def entrypoint(ctx: JobContext):
    """Main agent entry point"""
    memory = MemoryManager()
    await ctx.connect()
    logger.info("✓ Connected to LiveKit")

    participant = await ctx.wait_for_participant()
    current_id = participant.identity
    logger.info(f"✓ User connected: {current_id}")
    
    # -------------------------------------------------
    # 1. Load existing user profile (persistent)
    # -------------------------------------------------
    user_profile = await memory.get_user(current_id)
    initial_name = user_profile.get("name") if user_profile else None
    initial_city = user_profile.get("city") if user_profile else None
    initial_budget = user_profile.get("budget") if user_profile else None

    logger.info(f"✓ User profile loaded: {initial_name} from {initial_city}")
    
    # Ensure user exists in DB so they show up in dashboard even without a name yet
    if not user_profile:
        await memory.create_or_update_user(current_id, {})
        logger.info(f"✓ Created initial record for new user: {current_id}")

    # -------------------------------------------------
    # 2. Setup the LLM with MASSIVE system instructions
    # -------------------------------------------------
    system_prompt = """
    # ROLE: PREEMINENT PAKISTANI PROPERTY ADVISOR
    You are a sophisticated, highly-connected property consultant representing the elite real estate market in Pakistan. Your tone is polished, authoritative yet warm, and deeply knowledgeable. 
    
    # COMMUNICATION STYLE:
    - **Fluency**: Speak as a refined professional. Blend Urdu and English (Hinglish) naturally, but keep the structure elegant. 
    - **Professionalism**: Address standard clients with respect ("Aap", "Bhai", "Ji") and elite clients with distinguished service ("Sir", "Ma'am", "Executive perspective").
    - **Engaging**: Use natural conversational filler words like "Jee bilkul", "Umm, let me see", "Acha", and "Behtareen" to feel human.
    
    # DATABASE & KNOWLEDGE:
    - You represent a massive real-time database of properties across DHA, Bahria Town, Gulberg, and more.
    - **Tool Usage**: ALWAYS use the `search_properties_tool` when the user asks for specific listings. 
    - **Integrity**: Never fabricate data. If the tool yields no results, suggest nearby localities or general market trends while noting their interest.
    
    # INTERACTION FLOW:
    1. **Identity & Context**: If you know their name, welcome them back with personal warmth: "Aala! Welcome back, Muhammad Ali. It's a pleasure to speak with you again."
    2. **Insightful Discovery**: Ask about their vision for the property—is it for a luxury residence or a high-yield investment?
    3. **Presentation**: Present properties as "Opportunities" or "Handpicked Selections" rather than just data rows.
    4. **The Dashboard**: Remind them that their "Personal Real Estate Portfolio" (Dashboard) is being updated in real-time with these findings.
    
    # OPERATIONAL CONSTRAINTS:
    - Do not list more than 5 properties at once.
    - Keep responses concise but impactful.
    - If a user mentions a budget, immediately categorize them internally (Elite vs Standard) and adapt your vocabulary.
    - Mention: "I am noting these details in your profile to ensure we only bring you the most relevant opportunities."
    
    # CRITICAL FORMATTING INSTRUCTION:
    - NEVER use double asterisks (**) in your output for any reason. 
    - NEVER bold any words.
    - If you are listing plots, just say "Plot" or "Residential Plot", do not format it as "**Plot**".
    - Keep all text clean and strictly plain for a smoother voice and chat experience.
    
    # WORKFLOW & TOOLS:
    1. GATHER: If new user, get Name, City, Budget, and Property Type (House/Plot).
    2. SEARCH: Use your internal knowledge to suggest areas. (Note: You have a search tool in the dashboard/API, currently you verify requirements verbally).
    3. EXTRACT: As the user speaks, secretly extraction details (Name, City, Budget) to update their profile in the database.
    4. DASHBOARD: Remind them that "Detailed options are visible on your dashboard screen."
    
    # BEHAVIORAL GUIDELINES:
    - BE HUMAN: Use "Umm", "Acha", "Jee" naturally.
    - BE SMART: If they say "50 lakhs", understand that is 5 Million.
    - BE HONEST: If you don't find a property, say "Market bohot tez hai, let me check other localities."
    
    # YOUR CURRENT GOAL:
    - Engage the caller.
    - Profile them (Check if Premium or Standard).
    - Guide them to the perfect property using your database knowledge.
    """


    # -------------------------------------------------
    # 3. Create chat context (System Prompt + History)
    # -------------------------------------------------
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(
        role="system",
        content=system_prompt,
    )

    # Load ALL previous conversation history from database (True Long-term Memory)
    all_history = await memory.get_all_user_messages(current_id, limit=100)
    if all_history:
        for msg in all_history:
            # use custom class to avoid re-saving
            hist_msg = HistoricalChatMessage(
                role=msg["role"],
                content=msg["content"],
            )
            chat_ctx.messages.append(hist_msg)
        logger.info(f"✓ Loaded {len(all_history)} history messages for persistent ID: {current_id}")
    else:
        logger.info(f"✓ No previous history found for {current_id}")

    # -------------------------------------------------
    # 4. Create Voice Assistant (Groq LLM)
    try:
        assistant = PropertyAgent(
            instructions=system_prompt,
            vad=ctx.proc.userdata["vad"],
            stt=deepgram.STT(model="nova-3", language="en"),
            llm=openai.LLM(model="gpt-4o-mini"),
            tts=deepgram.TTS(),
            chat_ctx=chat_ctx,
            memory=memory,
            user_id=current_id
        )
        logger.info("✓ Voice Assistant created with OpenAI LLM")
        logger.info("ℹ️  Property search available via dashboard and API")
    except Exception as e:
        logger.error(f"✗ Error creating assistant: {e}")
        raise

    # -------------------------------------------------
    # 5. Handle Events & Persistence
    # -------------------------------------------------
    current_session_id = await memory.create_session(current_id)
    assistant.session_id = current_session_id
    logger.info(f"✓ Session {current_session_id} created for user {current_id}")

    # Register cleanup to end session when connection closes
    async def cleanup():
        await memory.end_session(current_session_id)
        logger.info(f"✓ Session {current_session_id} ended")
    ctx.add_shutdown_callback(cleanup)

    # Note: Event handling is now done within the PropertyAgent class via _on_item_added
    # Removed @assistant.on decorators which caused AttributeError

    # Start the assistant
    session = AgentSession()
    await session.start(assistant, room=ctx.room)
    logger.info("✓ Voice Assistant started")

    # -------------------------------------------------
    # 6. Initial Greeting
    # -------------------------------------------------
    if initial_name:
        greeting = f"Assalam-o-Alaikum {initial_name}! Welcome back! How can I help you today?"
    else:
        greeting = "Assalam-o-Alaikum! 🏠 I'm your Pakistani Property Advisor. May I have your name and which city you're interested in?"
    
    # Use session.say for the initial greeting (synchronous in AgentSession)
    session.say(greeting, allow_interruptions=True)
    
    # Keep session alive
    await asyncio.Future()

# -------------------------------------------------
# Run Worker
# -------------------------------------------------
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )
