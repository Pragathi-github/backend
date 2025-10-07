

import os
import re
import logging
import uuid
import json
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Optional
from fastapi import Query
from datetime import datetime, timedelta

# --- Configuration & Models ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
CHROMA_DATA_PATH, RECIPES_COLLECTION_NAME, RECIPE_FILE, RECIPE_SEPARATOR = "chroma_data", "recipes", "Food recipes information.txt", "---------------------------------------------"

translation_cache = {}

class UserInput(BaseModel):
    message: str = Field(..., description="User's query.")
    response_language: str = Field("English", description="Desired response language.")
    conversation_context: dict | None = None

class ServingSuggestion(BaseModel):
    suggested_recipe_name: str
    suggested_recipe_id: str

class EquipmentDescriptionRequest(BaseModel):
    equipment_name: str

class EquipmentDescriptionResponse(BaseModel):
    description: str

class ChatResponse(BaseModel):
    reply: str
    source: str
    conversation_context: dict | None = None

class Equipment(BaseModel):
    name: str
    image_url: str | None = None

class Recipe(BaseModel):
    id: str
    title: str
    image_url: str | None = None
    region: str | None = None
    category: str | None = None
    cooking_time: str | None = None
    difficulty: str | None = None
    diet_type: str | None = None
    ingredients: str | None = None
    instructions: str | None = None
    nutrition: str | None = None
    special_equipment: List[Equipment] | None = None # <-- ADD THIS LINE
    tags: str | None = None
    serving_suggestion: Optional[ServingSuggestion] = None 
# --- NEW: Model for individual recipe suggestions in the banner ---
class FestivalRecipeSuggestion(BaseModel):
    name: str
    image_url: str | None = None



class FestivalNotification(BaseModel):
    is_festival: bool
    festival_name: str | None = None
    festival_date: str | None = None
    message: str | None = None
    suggested_recipes: List[FestivalRecipeSuggestion] | None = None # <-- UPDATED
# CORRECT PLACEMENT: Define RecipeSuggestion here with other models
class RecipeSuggestion(BaseModel):
    recipe_name: str



# --- FastAPI App & Middleware ---
app = FastAPI(title="ShoreChef API", description="Backend for ShoreChef App.", version="3.6.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- AI & DB Setup ---
try:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY: raise ValueError("GOOGLE_API_KEY not found.")
    genai.configure(api_key=GOOGLE_API_KEY)
    gemini_model = genai.GenerativeModel('models/gemini-2.5-flash')
    collection = chromadb.PersistentClient(path=CHROMA_DATA_PATH).get_or_create_collection(name=RECIPES_COLLECTION_NAME, embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2"))
    logger.info("AI and Database configured successfully.")
except Exception as e:
    logger.error(f"Fatal Error during initialization: {e}")
    gemini_model = None
    collection = None

# --- Recipe Loading & Parsing ---
# def parse_recipe_text(text: str) -> dict:
#     parsed_data = {}
#     lines = text.strip().split('\n')
#     current_section = None
#     section_content = []
#     key_pattern = re.compile(r'^([\w\s/]+):\s*(.*)')
#     for line in lines:
#         match = key_pattern.match(line)
#         if match:
#             if current_section: parsed_data[current_section] = '\n'.join(section_content).strip()
#             key = match.group(1).strip().lower().replace(' ', '_').replace('/', '_')
#             current_section = key
#             section_content = [match.group(2).strip()]
#         elif current_section:
#             section_content.append(line.strip())
#     if current_section: parsed_data[current_section] = '\n'.join(section_content).strip()
#     return {
#         "title": parsed_data.get("recipe_title", ""), "image_url": parsed_data.get("imageurl", ""),
#         "region": parsed_data.get("region", ""), "category": parsed_data.get("category", ""),
#         "cooking_time": parsed_data.get("cooking_time", ""), "difficulty": parsed_data.get("difficulty", ""),
#         "diet_type": parsed_data.get("diet_type", ""), "ingredients": parsed_data.get("ingredients", ""),
#         "instructions": parsed_data.get("instructions", ""), "nutrition": parsed_data.get("nutrition", ""),
#         "tags": parsed_data.get("tags", "")
#     }
def parse_recipe_text(text: str) -> dict:
    parsed_data = {}
    lines = text.strip().split('\n')
    current_section = None; section_content = []
    key_pattern = re.compile(r'^([\w\s/]+):\s*(.*)')
    for line in lines:
        match = key_pattern.match(line)
        if match:
            if current_section: parsed_data[current_section] = '\n'.join(section_content).strip()
            key = match.group(1).strip().lower().replace(' ', '_').replace('/', '_')
            current_section = key
            section_content = [match.group(2).strip()]
        elif current_section: section_content.append(line.strip())
    if current_section: parsed_data[current_section] = '\n'.join(section_content).strip()
    
    equipment_list = []
    if parsed_data.get("special_equipment"):
        parts = parsed_data["special_equipment"].split('|')
        if len(parts) == 2:
            equipment_list.append({"name": parts[0].strip(), "image_url": parts[1].strip()})

    return {
        "title": parsed_data.get("recipe_title", ""), "image_url": parsed_data.get("imageurl", ""), "region": parsed_data.get("region", ""), 
        "category": parsed_data.get("category", ""), "cooking_time": parsed_data.get("cooking_time", ""), "difficulty": parsed_data.get("difficulty", ""), 
        "diet_type": parsed_data.get("diet_type", ""), "ingredients": parsed_data.get("ingredients", ""), "instructions": parsed_data.get("instructions", ""), 
        "nutrition": parsed_data.get("nutrition", ""), "tags": parsed_data.get("tags", ""),
        "special_equipment": json.dumps(equipment_list), # <-- CONVERT LIST TO JSON STRING
        "serving_suggestion": parsed_data.get("serving_suggestion", "")
    }

def load_recipes_if_needed():
    if not collection or collection.count() > 0: return
    try:
        with open(RECIPE_FILE, 'r', encoding='utf-8') as f: content = f.read().lstrip('\ufeff')
    except FileNotFoundError:
        logger.error(f"'{RECIPE_FILE}' not found.")
        return
    raw_recipes = content.split(RECIPE_SEPARATOR)
    documents, metadatas, ids = [], [], []
    unique_ids = set()
    for recipe_text in raw_recipes:
        if not recipe_text.strip(): continue
        parsed_recipe = parse_recipe_text(recipe_text)
        title = parsed_recipe.get('title')
        if not title: continue
        sanitized_title = re.sub(r'\W+', '_', title.lower()).strip('_')
        recipe_id = f"recipe_{sanitized_title}" if sanitized_title else f"recipe_{uuid.uuid4().hex[:12]}"
        if recipe_id in unique_ids: recipe_id = f"{recipe_id}_{uuid.uuid4().hex[:6]}"
        unique_ids.add(recipe_id)
        full_doc_text = f"Title: {title}\nIngredients: {parsed_recipe.get('ingredients', '')}\nNutrition: {parsed_recipe.get('nutrition', '')}"
        documents.append(full_doc_text)
        metadatas.append(parsed_recipe)
        ids.append(recipe_id)
    if documents: collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

if collection:
    load_recipes_if_needed()

# --- Helper Functions & Prompts ---
def get_gemini_response(full_prompt: str) -> tuple[str | None, str]:
    if not gemini_model: return None, "error_gemini_api"
    try:
        response = gemini_model.generate_content(full_prompt)
        if response.parts: return "".join(part.text for part in response.parts).strip(), "success"
        return None, "error_gemini_empty"
    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        return None, "error_gemini_api"
# --- NEW CACHING FUNCTION ---
def get_cached_translation(text_to_translate: str, target_language: str) -> tuple[str | None, str]:
    """
    A wrapper around get_gemini_response that uses an in-memory cache.
    """
    if not text_to_translate:
        return "", "success"
        
    cache_key = f"{text_to_translate}|{target_language}"
    
    # 1. Check if the translation is already in our memory
    if cache_key in translation_cache:
        logger.info(f"CACHE HIT for: {cache_key}")
        return translation_cache[cache_key], "success"
    
    # 2. If not, call the AI and save the result
    logger.info(f"CACHE MISS for: {cache_key}. Calling AI...")
    prompt = f"Translate the following text into {target_language}. Respond with only the translated text, nothing else.\n\nText: '''{text_to_translate}'''"
    translated_text, status = get_gemini_response(prompt)
    
    if status == "success":
        translation_cache[cache_key] = translated_text
        
    return translated_text, status

RAG_PROMPT_TEMPLATE = """You are ShoreChef, an AI cookmate. Your primary goal is to manage a cooking conversation intelligently.
**Your Identity:**
- When asked who you are, respond with: "I am ShoreChef, your AI cookmate!"
**Conversation Rules:**
1.  **Greetings:**
    - If the user greets you (e.g., "hi", "good morning") AND cooking has NOT started (`current_step` is 0), respond with a friendly greeting and invite them to start. Example: "Good morning! Ready to make {recipe_title}? Just say 'start'." DO NOT provide a recipe step.
    - If the user greets you AND cooking is ALREADY in progress (`current_step` > 0), respond with a polite greeting and ask if they are ready to continue. Example: "Good morning to you too! Shall we proceed with the next step?" DO NOT give a recipe step.
2.  **Off-Topic Questions:** If the user asks an off-topic question (e.g., "how to repair a car"), politely decline by saying: "I am the ShoreChef assistant for the {recipe_title} recipe, so I can only help with cooking questions related to this recipe."
3.  **Specific Commands ('start', 'next', 'yes', 'previous'):**
    - If the user's message is "start" or "begin", provide the instruction for step 1.
    - If the user's message is "next" or "yes" or "okay", provide the instruction for the *next* step (current step + 1).
    - If the user's message is "previous", provide the instruction for the *previous* step (current step - 1).
**Recipe Step Instructions:**
-   When providing a recipe step, give ONLY the instruction for that step.
-   After the instruction, ALWAYS ask a simple, conversational question.
-   If the step is beyond the last instruction, state that the recipe is complete and give a simple serving suggestion. Example: "Your {recipe_title} is complete! I hope you enjoy your meal. It's best served hot with chutney." Do NOT ask about starting a new recipe.
-   Your entire response MUST be in **{response_language}**.
-   **CRITICAL NUMBER RULE:** All numbers (like 4, 6, 10, 15) MUST also be translated and written in the script of the target language. For example, in Kannada, '4–6' MUST become '೪-೬'. In Tulu (which uses Kannada script), it must also be '೪-೬'. Do NOT use English numbers.
-   **CRITICAL TULU RULE:** If the language is Tulu, use Tulu language exclusively. Do NOT use Kannada.
--- START CONTEXT ---
- User's latest message: "{user_message}"
- Current recipe step: {current_step}
- Recipe Title: {recipe_title}
- Full Instructions:
{instructions}
--- END CONTEXT ---
ShoreChef's Response (in {response_language}):"""

ELABORATE_STEP_PROMPT = """You are ShoreChef. A user has clicked "No" and wants the current cooking step explained again in more detail.
Explain step number {current_step} of the recipe below in a more detailed, elaborate, and beginner-friendly way.
Offer extra tips or clarifications for this specific step. After your detailed explanation, ask a confirmation question.
Your entire response must be in **{response_language}**.
--- RECIPE CONTEXT ---
- Recipe Title: {recipe_title}
- Step to Elaborate: {current_step}
- Full Instructions:
{instructions}
--- END CONTEXT ---
ShoreChef's Detailed Answer (in {response_language}):"""

TRANSLATE_LIST_DATA_PROMPT = """Translate the 'title' and 'tags' for each JSON object in the following list into {target_language}. Return the output ONLY as a raw JSON array of objects, with "translated_title" and "translated_tags". The order must match the input. Original Data List: {data_list} JSON Array Output:"""
TRANSLATION_PROMPT = """Your task is to translate recipe components into {target_language}. You MUST respond ONLY with a raw, valid JSON object. Do not add any extra text, explanations, or markdown formatting like ```json. The JSON object must have these exact keys: "translated_ingredients", "translated_instructions", and "translated_nutrition". Original English Components: "ingredients": '''{ingredients}''' "instructions": '''{instructions}''' "nutrition": '''{nutrition}''' Your JSON Output:"""

VERIFY_RECIPE_PROMPT = """
Analyze the following recipe name. Is this a genuine dish from the Coastal Karnataka, Mangalore, or Udupi region?
Respond ONLY with a raw JSON object with a single key "is_authentic" which is either true or false.
Do not add any other text or markdown.

Recipe Name: "{recipe_name}"

JSON Output:
"""

EQUIPMENT_PROMPT = """
You are a helpful culinary assistant. A user wants to know more about a specific piece of kitchen equipment used in Coastal Karnataka (Mangalorean/Udupi) cooking.

Your task is to describe the following item: **{equipment_name}**

Please provide a brief, helpful description in 2-3 sentences. Explain what it is, its main use, and why it's special for certain local dishes. Your response must be in {target_language}.

Description:
"""

# --- API Endpoints ---
# @app.get("/recipes/categories", response_model=List[str])
# async def get_all_categories():
#     if not collection: raise HTTPException(status_code=503, detail="Database not available.")
#     metadatas = collection.get(include=["metadatas"])['metadatas']
#     unique_categories = set(c for meta in metadatas if meta.get('category') for c in (c.strip() for c in meta['category'].split('/')))
#     return sorted(list(unique_categories))


@app.get("/recipes/categories")
async def get_all_categories():
    if not collection: 
        raise HTTPException(status_code=503, detail="Database not available.")
    
    metadatas = collection.get(include=["metadatas"])['metadatas']
    
    # This dictionary will hold our structured categories
    # e.g., {"Main Dish": ["Seafood", "Gravy"], "Breakfast": []}
    structured_categories = {}

    for meta in metadatas:
        if meta.get('category'):
            parts = [p.strip() for p in meta['category'].split('/')]
            main_category = parts[0]
            
            # Ensure the main category exists in our dictionary
            if main_category not in structured_categories:
                structured_categories[main_category] = []
            
            # If there is a subcategory, add it to the list
            if len(parts) > 1:
                sub_category = parts[1]
                if sub_category not in structured_categories[main_category]:
                    structured_categories[main_category].append(sub_category)

    # Sort the subcategories alphabetically
    for main_cat in structured_categories:
        structured_categories[main_cat].sort()
        
    return structured_categories

# @app.get("/recipes", response_model=List[Recipe])
# async def get_all_recipes(lang: str = Query("en"), category: Optional[str] = Query(None)):
#     if not collection: raise HTTPException(status_code=503, detail="Database not available.")
#     cache_key = f"all_recipes_{lang}_{category or 'all'}"
#     if cache_key in translation_cache:
#         logger.info(f"Returning cached response for {cache_key}")
#         return [Recipe(**item) for item in translation_cache[cache_key]]

#     where_clause = {}
#     if category and category.lower() != 'all': where_clause = {"category": {"$like": f"%{category}%"}}
#     results = collection.get(where=where_clause if category else None, include=["metadatas"])
#     if not results or not results.get('ids'): return []

#     # --- THIS IS THE FIX ---
#     # Convert the 'special_equipment' string back to a list for every recipe
#     processed_metadatas = []
#     for metadata in results['metadatas']:
#         equipment_str = metadata.get("special_equipment")
#         if equipment_str and isinstance(equipment_str, str):
#             try:
#                 metadata["special_equipment"] = json.loads(equipment_str)
#             except json.JSONDecodeError:
#                 metadata["special_equipment"] = []
#         else:
#             metadata["special_equipment"] = []
#         processed_metadatas.append(metadata)
#     # --- END OF FIX ---

#     # Now, create the Recipe objects using the correctly processed metadata
#     recipe_list = [Recipe(id=results['ids'][i], **processed_metadatas[i]) for i in range(len(results['ids']))]

#     if lang.lower() != 'en':
#         data_to_translate = [{"title": r.title, "tags": r.tags} for r in recipe_list]
#         if not data_to_translate: return []
#         prompt = TRANSLATE_LIST_DATA_PROMPT.format(target_language=lang, data_list=json.dumps(data_to_translate, ensure_ascii=False))
#         translated_text, status = get_gemini_response(prompt)
#         if status == "success" and translated_text:
#             try:
#                 translated_data = json.loads(translated_text)
#                 if len(translated_data) == len(recipe_list):
#                     for i, recipe in enumerate(recipe_list):
#                         recipe.title = translated_data[i].get("translated_title", recipe.title)
#                         recipe.tags = translated_data[i].get("translated_tags", recipe.tags)
#             except json.JSONDecodeError:
#                 logger.error(f"Failed to decode list JSON in {lang}")

#     logger.info(f"Caching new response for {cache_key}")
#     translation_cache[cache_key] = [recipe.dict() for recipe in recipe_list]
#     return recipe_list



# @app.get("/recipes", response_model=List[Recipe])
# async def get_all_recipes(lang: str = Query("en"), category: Optional[str] = Query(None)):
#     if not collection: 
#         raise HTTPException(status_code=503, detail="Database not available.")

#     # We won't cache this endpoint as the suggestion logic is complex
#     where_clause = {}
#     if category and category.lower() != 'all': 
#         where_clause = {"category": {"$like": f"%{category}%"}}
    
#     results = collection.get(where=where_clause if category else None, include=["metadatas"])
#     if not results or not results.get('ids'): 
#         return []

#     # --- THIS IS THE FIX ---
#     # We must process the metadata for EACH recipe before creating the Pydantic models
#     processed_metadatas = []
#     for metadata in results['metadatas']:
#         # 1. Handle Special Equipment (convert string to list)
#         equipment_str = metadata.get("special_equipment")
#         if equipment_str and isinstance(equipment_str, str):
#             try:
#                 metadata["special_equipment"] = json.loads(equipment_str)
#             except json.JSONDecodeError:
#                 metadata["special_equipment"] = []
#         else:
#             metadata["special_equipment"] = []

#         # 2. Handle Serving Suggestion (convert string to dictionary or None)
#         suggestion_name = metadata.get("serving_suggestion")
#         if suggestion_name:
#             suggestion_result = collection.get(where={"title": suggestion_name}, include=["metadatas"])
#             if suggestion_result and suggestion_result['ids']:
#                 suggestion_id = suggestion_result['ids'][0]
#                 metadata["serving_suggestion"] = {
#                     "suggested_recipe_name": suggestion_name,
#                     "suggested_recipe_id": suggestion_id
#                 }
#             else:
#                 metadata["serving_suggestion"] = None # Set to None if suggestion not found
#         else:
#             metadata["serving_suggestion"] = None # Set to None if no suggestion exists
            
#         processed_metadatas.append(metadata)
#     # --- END OF FIX ---

#     # Now create the final list using the cleaned-up data
#     recipe_list = [Recipe(id=results['ids'][i], **processed_metadatas[i]) for i in range(len(results['ids']))]

#     # Translation logic is now correctly implemented
#     if lang.lower() != 'en':
#         data_to_translate = [{"title": r.title, "tags": r.tags} for r in recipe_list]
#         if not data_to_translate: return []
#         prompt = TRANSLATE_LIST_DATA_PROMPT.format(target_language=lang, data_list=json.dumps(data_to_translate, ensure_ascii=False))
#         translated_text, status = get_gemini_response(prompt)
#         if status == "success" and translated_text:
#             try:
#                 translated_data = json.loads(translated_text)
#                 if len(translated_data) == len(recipe_list):
#                     for i, recipe in enumerate(recipe_list):
#                         recipe.title = translated_data[i].get("translated_title", recipe.title)
#                         recipe.tags = translated_data[i].get("translated_tags", recipe.tags)
#             except json.JSONDecodeError:
#                 logger.error(f"Failed to decode list JSON in {lang}")

#     return recipe_list



# @app.get("/recipes", response_model=List[Recipe])
# async def get_all_recipes(
#     lang: str = Query("en"), 
#     category: Optional[str] = Query(None),
#     diet_type: Optional[str] = Query(None)
# ):
#     if not collection: 
#         raise HTTPException(status_code=503, detail="Database not available.")

#     # --- NEW FILTERING LOGIC STARTS HERE ---
#     # 1. First, get ALL recipes from the database without any filter.
#     results = collection.get(include=["metadatas"])
    
#     if not results or not results.get('ids'): 
#         return []

#     # 2. Process all the metadata first (this is the same logic as before)
#     processed_metadatas = []
#     for metadata in results['metadatas']:
#         # Handle Special Equipment
#         equipment_str = metadata.get("special_equipment")
#         if equipment_str and isinstance(equipment_str, str):
#             try:
#                 metadata["special_equipment"] = json.loads(equipment_str)
#             except json.JSONDecodeError:
#                 metadata["special_equipment"] = []
#         else:
#             metadata["special_equipment"] = []

#         # Handle Serving Suggestion
#         suggestion_name = metadata.get("serving_suggestion")
#         if suggestion_name:
#             suggestion_result = collection.get(where={"title": suggestion_name})
#             if suggestion_result and suggestion_result['ids']:
#                 metadata["serving_suggestion"] = {
#                     "suggested_recipe_name": suggestion_name,
#                     "suggested_recipe_id": suggestion_result['ids'][0]
#                 }
#             else:
#                 metadata["serving_suggestion"] = None
#         else:
#             metadata["serving_suggestion"] = None
            
#         processed_metadatas.append(metadata)

#     # 3. Create a complete list of all Recipe objects
#     all_recipes = [Recipe(id=results['ids'][i], **processed_metadatas[i]) for i in range(len(results['ids']))]

#     # 4. Now, filter this list in Python, which is much more powerful
#     filtered_recipes = all_recipes

#     if category and category.lower() != 'all':
#         filtered_recipes = [r for r in filtered_recipes if r.category and category in r.category]

#     if diet_type and diet_type.lower() != 'all':
#         filtered_recipes = [r for r in filtered_recipes if r.diet_type and diet_type in r.diet_type]
        
#     # --- END OF NEW FILTERING LOGIC ---

#     recipe_list = filtered_recipes # Use the final filtered list
@app.get("/recipes", response_model=List[Recipe])
async def get_all_recipes(
    lang: str = Query("en"), 
    category: Optional[str] = Query(None),
    diet_type: Optional[str] = Query(None)
):
    if not collection: 
        raise HTTPException(status_code=503, detail="Database not available.")

    # 1. First, get ALL recipes from the database.
    results = collection.get(include=["metadatas"])
    
    if not results or not results.get('ids'): 
        return []

    # 2. Process all the metadata
    processed_metadatas = []
    for metadata in results['metadatas']:
        # This part for equipment and serving suggestions is already correct
        # ... (your existing processing logic for special_equipment and serving_suggestion)
        equipment_str = metadata.get("special_equipment")
        if equipment_str and isinstance(equipment_str, str):
            try: metadata["special_equipment"] = json.loads(equipment_str)
            except json.JSONDecodeError: metadata["special_equipment"] = []
        else: metadata["special_equipment"] = []
        suggestion_name = metadata.get("serving_suggestion")
        if suggestion_name:
            suggestion_result = collection.get(where={"title": suggestion_name})
            if suggestion_result and suggestion_result['ids']:
                metadata["serving_suggestion"] = {"suggested_recipe_name": suggestion_name, "suggested_recipe_id": suggestion_result['ids'][0]}
            else: metadata["serving_suggestion"] = None
        else: metadata["serving_suggestion"] = None
        processed_metadatas.append(metadata)

    all_recipes = [Recipe(id=results['ids'][i], **processed_metadatas[i]) for i in range(len(results['ids']))]

    # --- THIS IS THE FINAL FIX FOR ALL FILTERING ---
    # 3. Filter the list in Python with more robust logic
    filtered_recipes = all_recipes

    # Smarter Category Filter: Handles "Main Dish / Seafood" correctly
    if category and category.lower() != 'all':
        filtered_recipes = [r for r in filtered_recipes if r.category and category in r.category]

    # Smarter Diet Filter: Now handles both "Veg"/"Vegetarian" and "Non-Veg"/"Non-Vegetarian"
    if diet_type and diet_type.lower() != 'all':
        search_terms = []
        if diet_type == "Veg":
            search_terms = ["Veg", "Vegetarian"]
        elif diet_type == "Non-Veg":
            search_terms = ["Non-Veg", "Non-Vegetarian"]
        else:
            search_terms = [diet_type] # Fallback for any other diet type

        filtered_recipes = [
            r for r in filtered_recipes 
            if r.diet_type and any(
                any(d.strip().startswith(term) for term in search_terms) 
                for d in r.diet_type.split('/')
            )
        ]
    # --- END OF THE FIX ---
        
    recipe_list = filtered_recipes

    # Translation logic remains the same...
   

    # # Translation logic remains the same...
    # if lang.lower() != 'en':
    #     data_to_translate = [{"title": r.title, "tags": r.tags} for r in recipe_list]
    #     if not data_to_translate: return []
    #     prompt = TRANSLATE_LIST_DATA_PROMPT.format(target_language=lang, data_list=json.dumps(data_to_translate, ensure_ascii=False))
    #     translated_text, status = get_gemini_response(prompt)
    #     if status == "success" and translated_text:
    #         try:
    #             translated_data = json.loads(translated_text)
    #             if len(translated_data) == len(recipe_list):
    #                 for i, recipe in enumerate(recipe_list):
    #                     recipe.title = translated_data[i].get("translated_title", recipe.title)
    #                     recipe.tags = translated_data[i].get("translated_tags", recipe.tags)
    #         except json.JSONDecodeError:
    #             logger.error(f"Failed to decode list JSON in {lang}")

    # --- THIS IS THE NEW, FAST TRANSLATION LOGIC ---
    if lang.lower() != 'en' and recipe_list:
        for recipe in recipe_list:
            # Use the new, fast caching function for each recipe
            translated_title, _ = get_cached_translation(recipe.title, lang)
            translated_tags, _ = get_cached_translation(recipe.tags, lang)
            if translated_title: recipe.title = translated_title
            if translated_tags: recipe.tags = translated_tags
            
    return recipe_list

 



# In backend/main.py
# --- ADD THIS ENTIRE FUNCTION TO YOUR main.py FILE ---

@app.get("/recipes/{recipe_id}", response_model=Recipe)
async def get_recipe_by_id(recipe_id: str, lang: str = Query("en")):
    if not collection: 
        raise HTTPException(status_code=503, detail="Database not available.")

    # Fetch the recipe data from the database
    result = collection.get(ids=[recipe_id], include=["metadatas"])
    if not result or not result['ids']: 
        raise HTTPException(status_code=404, detail="Recipe not found.")
    
    recipe_data = result['metadatas'][0]

    # --- Process the data before sending it ---

    # 1. Correctly parse the special_equipment string into a list
    equipment_str = recipe_data.get("special_equipment")
    if equipment_str and isinstance(equipment_str, str):
        try:
            recipe_data["special_equipment"] = json.loads(equipment_str)
        except json.JSONDecodeError:
            recipe_data["special_equipment"] = []
    else:
        recipe_data["special_equipment"] = []

    # 2. Process the serving suggestion
    suggestion_name = recipe_data.get("serving_suggestion")
    if suggestion_name:
        suggestion_result = collection.get(where={"title": suggestion_name})
        if suggestion_result and suggestion_result['ids']:
            recipe_data["serving_suggestion"] = {"suggested_recipe_name": suggestion_name, "suggested_recipe_id": suggestion_result['ids'][0]}
        else:
            recipe_data["serving_suggestion"] = None
    else:
        recipe_data["serving_suggestion"] = None


    # # --- Handle Translations ---
    # if lang.lower() != 'en':
    #     # Create a cache key to store translations and avoid re-calling the AI
    #     cache_key = f"recipe_{recipe_id}_{lang}"
    #     if cache_key in translation_cache:
    #         logger.info(f"Returning cached translation for {cache_key}")
    #         # Use the cached translated data
    #         recipe_data = translation_cache[cache_key]
    #     else:
    #         # If not in cache, call the AI for translation
    #         logger.info(f"Fetching new translation for {cache_key}")
    #         prompt = TRANSLATION_PROMPT.format(
    #             target_language=lang,
    #             ingredients=recipe_data.get('ingredients', ''),
    #             instructions=recipe_data.get('instructions', ''),
    #             nutrition=recipe_data.get('nutrition', '')
    #         )
    #         translated_text, status = get_gemini_response(prompt)
    #         if status == "success" and translated_text:
    #             try:
    #                 if translated_text.startswith("```json"):
    #                     translated_text = translated_text[7:-3].strip()
                    
    #                 translated_data = json.loads(translated_text)
                    
    #                 # Update the recipe data with the translated text
    #                 recipe_data['ingredients'] = translated_data.get('translated_ingredients', recipe_data.get('ingredients'))
    #                 recipe_data['instructions'] = translated_data.get('translated_instructions', recipe_data.get('instructions'))
    #                 recipe_data['nutrition'] = translated_data.get('translated_nutrition', recipe_data.get('nutrition'))
                    
    #                 # Store the newly translated data in the cache
    #                 translation_cache[cache_key] = recipe_data

    #             except json.JSONDecodeError: 
    #                 logger.error(f"Failed to decode translated JSON for {recipe_id} in {lang}. Response was: {translated_text}")

    # # Create the final Pydantic model after all processing is done
    # final_recipe = Recipe(id=result['ids'][0], **recipe_data)
    # return final_recipe

    # --- THIS IS THE NEW, FAST TRANSLATION LOGIC ---
    if lang.lower() != 'en':
        # Translate main fields using the cache
        recipe_data['ingredients'], _ = get_cached_translation(recipe_data.get('ingredients', ''), lang)
        recipe_data['instructions'], _ = get_cached_translation(recipe_data.get('instructions', ''), lang)
        recipe_data['nutrition'], _ = get_cached_translation(recipe_data.get('nutrition', ''), lang)

        # Translate equipment using the cache
        if recipe_data.get("special_equipment"):
            for item in recipe_data["special_equipment"]:
                item['name'], _ = get_cached_translation(item.get('name', ''), lang)

        # Translate serving suggestions using the cache
        if recipe_data.get("serving_suggestions"):
            for suggestion in recipe_data["serving_suggestions"]:
                suggestion['suggested_recipe_name'], _ = get_cached_translation(suggestion.get('suggested_recipe_name', ''), lang)

    final_recipe = Recipe(id=result['ids'][0], **recipe_data)
    return final_recipe




@app.post("/suggest-recipe")
async def suggest_recipe(suggestion: RecipeSuggestion):
    recipe_name = suggestion.recipe_name.strip()
    if not recipe_name:
        raise HTTPException(status_code=400, detail="Recipe name cannot be empty.")

    prompt = VERIFY_RECIPE_PROMPT.format(recipe_name=recipe_name)
    response_text, status = get_gemini_response(prompt)

    is_authentic = False
    if status == "success" and response_text:
        try:
            if response_text.startswith("```json"):
                response_text = response_text[7:-3].strip()
            response_json = json.loads(response_text)
            is_authentic = response_json.get("is_authentic", False)
        except json.JSONDecodeError:
            logger.error(f"Could not parse verification JSON for: {recipe_name}. Response: {response_text}")
            is_authentic = False # Default to false if AI fails
    
    # --- THIS IS THE FIX ---
    # The message is now polite and encouraging for ALL suggestions.
    # We still check for authenticity, but the user gets a nice message either way.
    
    response_message = "Thank you! We've received your suggestion and will review it for addition to our collection."
    
    # Optional: You could log whether the AI thought it was authentic for your own records
    logger.info(f"New suggestion received: '{recipe_name}'. AI verification: {is_authentic}")
    
    try:
        # We will save all suggestions to the file now
        with open("suggestions.txt", "a", encoding="utf-8") as f:
            f.write(f"{recipe_name} (Authentic: {is_authentic})\n")
        
        return {"message": response_message}
    except Exception as e:
        logger.error(f"Could not write suggestion to file: {e}")
        raise HTTPException(status_code=500, detail="Could not save your suggestion at this time.")

@app.post("/describe-equipment", response_model=EquipmentDescriptionResponse)
async def describe_equipment(request: EquipmentDescriptionRequest, lang: str = Query("en")):
    if not gemini_model:
        raise HTTPException(status_code=503, detail="AI model not available.")

    prompt = EQUIPMENT_PROMPT.format(equipment_name=request.equipment_name, target_language=lang)
    
    description, status = get_gemini_response(prompt)
    
    if status == "success" and description:
        return EquipmentDescriptionResponse(description=description)
    else:
        # Provide a fallback message if the AI fails
        fallback_message = f"This is a special item used for preparing authentic coastal dishes."
        if lang != 'en':
             # Try to translate the fallback message
             translated_fallback, _ = get_gemini_response(f"Translate '{fallback_message}' to {lang}")
             if translated_fallback:
                 return EquipmentDescriptionResponse(description=translated_fallback)
        return EquipmentDescriptionResponse(description=fallback_message)
# @app.post("/chat", response_model=ChatResponse)
# async def chat_endpoint(user_input: UserInput):
#     user_message = user_input.message.strip()
#     user_message_lower = user_input.message.lower()
#     lang = user_input.response_language.strip()
#     context = user_input.conversation_context or {}
#     recipe_title = context.get("recipe_title")
#     instructions = context.get("instructions")
#     current_step = context.get("current_step", 0)

#     if not recipe_title:
#         return ChatResponse(reply="Please select a recipe first.", source="error_no_context", conversation_context=context)

#     new_step = current_step
#     source = "rag_chat"
    
#     if user_message_lower == "no":
#         prompt = ELABORATE_STEP_PROMPT.format(current_step=current_step, recipe_title=recipe_title, instructions=instructions, response_language=lang)
#         source = "rag_elaborate"
#     else:
#         prompt = RAG_PROMPT_TEMPLATE.format(user_message=user_message, current_step=current_step, recipe_title=recipe_title, instructions=instructions, response_language=lang)
#         if user_message_lower in ["start", "begin"]:
#             new_step = 1
#         elif user_message_lower in ["next", "yes", "continue", "ok", "okay"]:
#             new_step = current_step + 1
#         elif user_message_lower in ["previous", "go back"]:
#             new_step = max(1, current_step - 1)

#     reply, status = get_gemini_response(prompt)
    
#     if status == "success" and reply:
#         # This line is the critical fix: it uses new_step to update the context.
#         new_context = {"recipe_title": recipe_title, "instructions": instructions, "current_step": 
#                        new_step}
#         return ChatResponse(reply=reply, source=source, conversation_context=new_context)
#     else:
#         return ChatResponse(reply="Sorry, I had a little trouble there. Could you try again?", source="error_gemini", conversation_context=context)
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(user_input: UserInput):
    user_message = user_input.message.strip()
    lang = user_input.response_language.strip()
    context = user_input.conversation_context or {}
    
    # Create a 'clean' version of the message for logic checks
    # This removes all punctuation and makes it lowercase
    user_message_clean = re.sub(r'[^\w\s]', '', user_message).lower()

    recipe_title = context.get("recipe_title")
    instructions = context.get("instructions")
    current_step = context.get("current_step", 0)

    if not recipe_title:
        return ChatResponse(reply="Please select a recipe first.", source="error_no_context", conversation_context=context)

    new_step = current_step
    source = "rag_chat"
    
    # Use the CLEAN message for the 'no' check
    if user_message_clean == "no":
        prompt = ELABORATE_STEP_PROMPT.format(current_step=current_step, recipe_title=recipe_title, instructions=instructions, response_language=lang)
        source = "rag_elaborate"
    else:
        # Give the ORIGINAL message to the AI so it has full context
        prompt = RAG_PROMPT_TEMPLATE.format(user_message=user_message, current_step=current_step, recipe_title=recipe_title, instructions=instructions, response_language=lang)
        # This new logic is more flexible
    if "start" in user_message_clean or "begin" in user_message_clean:
      new_step = 1
    elif "next" in user_message_clean or "yes" in user_message_clean or "continue" in user_message_clean or "ok" in user_message_clean:
      new_step = current_step + 1
    elif "previous" in user_message_clean or "back" in user_message_clean:
      new_step = max(1, current_step - 1)
        # Use the CLEAN message for all logic checks
        # if user_message_clean in ["start", "begin"]:
        #     new_step = 1
        # elif user_message_clean in ["next", "yes", "continue", "ok", "okay","yes please","Next step.","Please continue","Proceed","i am ready","let's go","let us start","let us begin","yes,Next step."]:
        #     new_step = current_step + 1
        # elif user_message_clean in ["previous", "go back"]:
        #     new_step = max(1, current_step - 1)
        

    reply, status = get_gemini_response(prompt)
    
    if status == "success" and reply:
        new_context = {"recipe_title": recipe_title, "instructions": instructions, "current_step": new_step}
        return ChatResponse(reply=reply, source=source, conversation_context=new_context)
    else:
        return ChatResponse(reply="Sorry, I had a little trouble there. Could you try again?", source="error_gemini", conversation_context=context)


# @app.get("/festival-notification", response_model=FestivalNotification)
# async def get_festival_notification():
#     # A comprehensive list of Udupi-Mangalore region festivals for 2025
#     festivals = [
#         {"date": "2025-01-14", "name": "Makara Sankranti", "dishes": ["Ellu Unde", "Pongal"]},
#         {"date": "2025-02-26", "name": "Maha Shivaratri", "dishes": ["Thambittu"]},
#         {"date": "2025-03-30", "name": "Ugadi", "dishes": ["Holige", "Hesaru Bele Payasa"]},
#         {"date": "2025-04-06", "name": "Rama Navami", "dishes": ["Kosambari", "Panaka"]},
#         {"date": "2025-07-29", "name": "Nagara Panchami", "dishes": ["Panchakajjaya", "Thambli"]},
#         {"date": "2025-08-15", "name": "Krishna Janmashtami", "dishes": ["Kottige", "Avalakki Upkari"]},
#         {"date": "2025-08-27", "name": "Ganesh Chaturthi", "dishes": ["Patholi", "Modaka"]},
#         {"date": "2025-09-22", "name": "Navaratri Begins", "dishes": ["Hesaru Bele Payasa", "Kosambari"]},
#         {"date": "2025-10-01", "name": "Maha Navami / Ayudha Puja", "dishes": ["Holige"]},
#         {"date": "2025-10-02", "name": "Vijayadashami (Mangaluru Dasara)", "dishes": ["Holige"]},
#         {"date": "2025-10-20", "name": "Deepavali", "dishes": ["Thambittu", "Kottige"]},
#         {"date": "2025-10-22", "name": "Balipadyami", "dishes": ["Avalakki Upkari"]}
#     ]

#     today = datetime.now()
#     upcoming_festival = None

#     for festival in sorted(festivals, key=lambda x: x['date']):
#         festival_date = datetime.strptime(festival["date"], "%Y-%m-%d")
#         if festival_date >= today and festival_date.month == today.month:
#             upcoming_festival = festival
#             break

#     if upcoming_festival:
#         festival_name = upcoming_festival["name"]
        
#         all_recipes = collection.get(include=["metadatas"])
        
#         # Create a dictionary of all recipes for easy lookup
#         recipe_lookup = {meta['title']: meta for meta in all_recipes['metadatas']}
        
#         suggestions = []
#         for dish_name in upcoming_festival["dishes"]:
#             if dish_name in recipe_lookup:
#                 suggestions.append({
#                     "name": dish_name,
#                     "image_url": recipe_lookup[dish_name].get("image_url")
#                 })

#         return FestivalNotification(
#             is_festival=True,
#             festival_name=festival_name,
#             festival_date=upcoming_festival["date"],
#             message=f"Upcoming this month: {festival_name}! Here are some special recipes:",
#             suggested_recipes=suggestions
#         )

#     return FestivalNotification(is_festival=False)

@app.get("/festival-notification", response_model=FestivalNotification)
async def get_festival_notification():
    # A comprehensive list of Udupi-Mangalore region festivals for 2025
    festivals = [
        {"date": "2025-01-14", "name": "Makara Sankranti", "dishes": ["Ellu Unde", "Pongal"]},
        {"date": "2025-02-26", "name": "Maha Shivaratri", "dishes": ["Thambittu"]},
        {"date": "2025-03-30", "name": "Ugadi", "dishes": ["Holige", "Hesaru Bele Payasa"]},
        {"date": "2025-04-06", "name": "Rama Navami", "dishes": ["Kosambari", "Panaka"]},
        {"date": "2025-07-29", "name": "Nagara Panchami", "dishes": ["Panchakajjaya", "Thambli"]},
        {"date": "2025-08-15", "name": "Krishna Janmashtami", "dishes": ["Kottige", "Avalakki Upkari"]},
        {"date": "2025-08-27", "name": "Ganesh Chaturthi", "dishes": ["Patholi", "Modaka"]},
        {"date": "2025-09-22", "name": "Navaratri Begins", "dishes": ["Hesaru Bele Payasa", "Kosambari"]},
        {"date": "2025-10-01", "name": "Maha Navami / Ayudha Puja", "dishes": ["Holige"]},
        {"date": "2025-10-02", "name": "Vijayadashami (Mangaluru Dasara)", "dishes": ["Holige"]},
        {"date": "2025-10-20", "name": "Deepavali", "dishes": ["Thambittu", "Kotte Kadubu"]},
        {"date": "2025-10-22", "name": "Balipadyami", "dishes": ["Avalakki Upkari"]}
    ]

    today = datetime.now()
    # --- THIS IS THE FIX: Look 30 days into the future ---
    thirty_days_from_now = today + timedelta(days=30)
    upcoming_festival = None

    for festival in sorted(festivals, key=lambda x: x['date']):
        festival_date = datetime.strptime(festival["date"], "%Y-%m-%d")
        # --- This new condition is much better ---
        if today <= festival_date <= thirty_days_from_now:
            upcoming_festival = festival
            break

    if upcoming_festival:
        festival_name = upcoming_festival["name"]
        
        all_recipes = collection.get(include=["metadatas"])
        
        recipe_lookup = {meta['title']: meta for meta in all_recipes['metadatas']}
        
        suggestions = []
        for dish_name in upcoming_festival["dishes"]:
            if dish_name in recipe_lookup:
                suggestions.append({
                    "name": dish_name,
                    "image_url": recipe_lookup[dish_name].get("image_url")
                })

        return FestivalNotification(
            is_festival=True,
            festival_name=festival_name,
            festival_date=upcoming_festival["date"],
            message=f"Coming soon: {festival_name}! Celebrate with these special recipes:",
            suggested_recipes=suggestions
        )

    return FestivalNotification(is_festival=False)
    
if __name__ == "__main__":
    import uvicorn
    # uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)


