import os
import json
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional

import gradio as gr
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pymongo import MongoClient
from huggingface_hub import InferenceClient

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MONGO_URI = os.environ.get("MONGO_URI")
HF_TOKEN  = os.environ.get("HF_TOKEN")
MODEL_ID  = os.environ.get("MODEL_ID", "google/gemma-3-4b-it")

# ─────────────────────────────────────────────
# DB SETUP
# ─────────────────────────────────────────────
mongo = MongoClient(MONGO_URI)
db    = mongo["campusflow"]
users_col    = db["users"]
sessions_col = db["sessions"]
knowledge_col= db["knowledge"]   # announcements, schedule changes
schedule_col = db["schedule"]    # base schedule (classes + events)
settings_col = db["settings"]    # model system prompt override

# ─────────────────────────────────────────────
# HELPERS — AUTH
# ─────────────────────────────────────────────
def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def create_session(user_id: str) -> str:
    token = secrets.token_hex(32)
    sessions_col.insert_one({
        "token": token,
        "user_id": user_id,
        "created": datetime.utcnow(),
        "expires": datetime.utcnow() + timedelta(hours=12)
    })
    return token

def get_user_from_token(token: str) -> Optional[dict]:
    if not token:
        return None
    session = sessions_col.find_one({"token": token, "expires": {"$gt": datetime.utcnow()}})
    if not session:
        return None
    return users_col.find_one({"_id": session["user_id"]})

def require_admin(token: str) -> dict:
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user

# ─────────────────────────────────────────────
# HELPERS — AI
# ─────────────────────────────────────────────
hf_client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

def build_system_prompt() -> str:
    # 1. custom override from settings
    setting = settings_col.find_one({"key": "system_prompt"})
    if setting and setting.get("value"):
        base = setting["value"]
    else:
        base = (
            "You are CampusFlow AI, a helpful assistant for university students. "
            "Answer questions about class schedules, room locations, events, and announcements. "
            "Be brief, clear, and friendly. If you don't know something, say so honestly."
        )

    # 2. base schedule
    classes = list(schedule_col.find({"type": "class"}, {"_id": 0}))
    events  = list(schedule_col.find({"type": "event"}, {"_id": 0}))

    if classes:
        base += "\n\nBASE CLASS SCHEDULE:\n"
        for c in classes:
            base += f"- {c.get('subject')}: {c.get('day')} at {c.get('time')}, {c.get('room')}, {c.get('building','')}\n"

    if events:
        base += "\nBASE EVENTS:\n"
        for e in events:
            base += f"- {e.get('name')}: {e.get('date')} at {e.get('time')}, {e.get('location','')}\n"

    # 3. live knowledge (announcements + temp changes)
    knowledge = list(knowledge_col.find({"active": True}, {"_id": 0}).sort("created", -1).limit(30))
    temp_changes    = [k for k in knowledge if k.get("category") == "schedule_change"]
    announcements   = [k for k in knowledge if k.get("category") != "schedule_change"]

    if temp_changes:
        base += "\n⚠️ TEMPORARY SCHEDULE CHANGES (override base schedule):\n"
        for c in temp_changes:
            base += f"- {c.get('title')}: {c.get('message')} (added {c.get('date_added','')})\n"

    if announcements:
        base += "\n📢 LIVE ANNOUNCEMENTS:\n"
        for a in announcements:
            base += f"- [{a.get('category','general')}] {a.get('title')}: {a.get('message')} (added {a.get('date_added','')})\n"

    return base

# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────
api = FastAPI(title="CampusFlow AI API")
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Auth models ──
class RegisterReq(BaseModel):
    username: str
    password: str
    email: str

class LoginReq(BaseModel):
    username: str
    password: str

class ChatReq(BaseModel):
    message: str
    history: list = []

class KnowledgeReq(BaseModel):
    title: str
    message: str
    category: str  # schedule_change | event | cancellation | general

class ScheduleItemReq(BaseModel):
    type: str          # class | event
    subject: Optional[str] = None
    name: Optional[str] = None
    day: Optional[str] = None
    date: Optional[str] = None
    time: str
    room: Optional[str] = None
    location: Optional[str] = None
    building: Optional[str] = None

class PromptReq(BaseModel):
    prompt: str

class ModelReq(BaseModel):
    model_id: str

# ── AUTH ROUTES ──
@api.post("/api/register")
def register(req: RegisterReq):
    if users_col.find_one({"username": req.username}):
        raise HTTPException(400, "Username already taken")
    user_id = req.username
    users_col.insert_one({
        "_id": user_id,
        "username": req.username,
        "email": req.email,
        "password": hash_password(req.password),
        "role": "user",
        "created": datetime.utcnow()
    })
    return {"status": "registered", "note": "Your role is 'user'. Contact admin to upgrade."}

@api.post("/api/login")
def login(req: LoginReq):
    user = users_col.find_one({"username": req.username})
    if not user or user["password"] != hash_password(req.password):
        raise HTTPException(401, "Invalid credentials")
    token = create_session(user["_id"])
    return {"token": token, "role": user["role"], "username": user["username"]}

@api.post("/api/logout")
def logout(authorization: str = Header(None)):
    token = (authorization or "").replace("Bearer ", "")
    sessions_col.delete_one({"token": token})
    return {"status": "logged out"}

# ── CHAT ROUTE (public) ──
@api.post("/api/chat")
def chat(req: ChatReq):
    try:
        system_prompt = build_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        for turn in req.history[-6:]:
            messages.append({"role": "user",      "content": turn.get("user", "")})
            messages.append({"role": "assistant",  "content": turn.get("bot", "")})
        messages.append({"role": "user", "content": req.message})
        resp = hf_client.chat_completion(messages=messages, max_tokens=350)
        reply = resp.choices[0].message.content
        return {"reply": reply, "status": "ok"}
    except Exception as e:
        raise HTTPException(500, str(e))

# ── KNOWLEDGE ROUTES (admin only) ──
@api.get("/api/knowledge")
def list_knowledge(authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    items = list(knowledge_col.find({}, {"_id": 1, "title": 1, "message": 1,
                                         "category": 1, "active": 1, "date_added": 1}))
    for i in items:
        i["id"] = str(i.pop("_id"))
    return {"items": items}

@api.post("/api/knowledge")
def add_knowledge(req: KnowledgeReq, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    from bson import ObjectId
    doc = {
        "title": req.title,
        "message": req.message,
        "category": req.category,
        "active": True,
        "date_added": datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
        "created": datetime.utcnow()
    }
    result = knowledge_col.insert_one(doc)
    return {"status": "added", "id": str(result.inserted_id)}

@api.delete("/api/knowledge/{item_id}")
def delete_knowledge(item_id: str, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    from bson import ObjectId
    knowledge_col.delete_one({"_id": ObjectId(item_id)})
    return {"status": "deleted"}

@api.patch("/api/knowledge/{item_id}/toggle")
def toggle_knowledge(item_id: str, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    from bson import ObjectId
    item = knowledge_col.find_one({"_id": ObjectId(item_id)})
    if not item:
        raise HTTPException(404, "Not found")
    knowledge_col.update_one({"_id": ObjectId(item_id)}, {"$set": {"active": not item["active"]}})
    return {"status": "toggled", "active": not item["active"]}

# ── SCHEDULE ROUTES (admin only) ──
@api.get("/api/schedule")
def list_schedule(authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    items = list(schedule_col.find({}, {"_id": 1, "type": 1, "subject": 1, "name": 1,
                                        "day": 1, "date": 1, "time": 1, "room": 1,
                                        "location": 1, "building": 1}))
    for i in items:
        i["id"] = str(i.pop("_id"))
    return {"items": items}

@api.post("/api/schedule")
def add_schedule(req: ScheduleItemReq, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    doc = req.dict()
    doc["created"] = datetime.utcnow()
    result = schedule_col.insert_one(doc)
    return {"status": "added", "id": str(result.inserted_id)}

@api.delete("/api/schedule/{item_id}")
def delete_schedule(item_id: str, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    from bson import ObjectId
    schedule_col.delete_one({"_id": ObjectId(item_id)})
    return {"status": "deleted"}

# ── SETTINGS ROUTES (admin only) ──
@api.get("/api/settings/prompt")
def get_prompt(authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    s = settings_col.find_one({"key": "system_prompt"})
    return {"prompt": s["value"] if s else ""}

@api.post("/api/settings/prompt")
def set_prompt(req: PromptReq, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    settings_col.update_one({"key": "system_prompt"},
                             {"$set": {"value": req.prompt}}, upsert=True)
    return {"status": "saved"}

@api.get("/api/settings/model")
def get_model(authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    s = settings_col.find_one({"key": "model_id"})
    return {"model_id": s["value"] if s else MODEL_ID}

@api.post("/api/settings/model")
def set_model(req: ModelReq, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    settings_col.update_one({"key": "model_id"},
                             {"$set": {"value": req.model_id}}, upsert=True)
    global hf_client
    hf_client = InferenceClient(model=req.model_id, token=HF_TOKEN)
    return {"status": "model updated"}

# ── USERS ROUTE (admin only) ──
@api.get("/api/users")
def list_users(authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    items = list(users_col.find({}, {"password": 0}))
    for i in items:
        i["id"] = str(i.pop("_id"))
    return {"users": items}

@api.patch("/api/users/{username}/role")
def update_role(username: str, body: dict, authorization: str = Header(None)):
    require_admin((authorization or "").replace("Bearer ", ""))
    role = body.get("role", "user")
    users_col.update_one({"username": username}, {"$set": {"role": role}})
    return {"status": "updated"}

# ── HEALTH ──
@api.get("/api/health")
def health():
    return {"status": "online", "model": MODEL_ID}

# ─────────────────────────────────────────────
# GRADIO ADMIN PANEL (mounted at /admin)
# ─────────────────────────────────────────────
session_store = {}  # token -> username in-memory for Gradio UI

def gradio_login(username, password):
    user = users_col.find_one({"username": username})
    if not user or user["password"] != hash_password(password):
        return "❌ Invalid credentials.", gr.update(visible=False), gr.update(visible=True), ""
    if user.get("role") != "admin":
        return "❌ You are not an admin. Contact the database admin to upgrade your role.", gr.update(visible=False), gr.update(visible=True), ""
    token = create_session(user["_id"])
    return f"✅ Welcome, {username}!", gr.update(visible=True), gr.update(visible=False), token

def gradio_register(username, email, password):
    if users_col.find_one({"username": username}):
        return "❌ Username already taken."
    users_col.insert_one({
        "_id": username,
        "username": username,
        "email": email,
        "password": hash_password(password),
        "role": "user",
        "created": datetime.utcnow()
    })
    return "✅ Registered! You are assigned 'user' role. Ask the admin to upgrade you in MongoDB Atlas."

def gradio_add_knowledge(token, title, message, category):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    knowledge_col.insert_one({
        "title": title, "message": message, "category": category,
        "active": True,
        "date_added": datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
        "created": datetime.utcnow()
    })
    return "✅ Added!"

def gradio_list_knowledge(token):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    items = list(knowledge_col.find({}, {"title": 1, "message": 1, "category": 1, "active": 1, "date_added": 1}))
    if not items:
        return "No knowledge entries yet."
    lines = []
    for i in items:
        status = "✅ Active" if i.get("active") else "⏸ Inactive"
        lines.append(f"**[{i.get('category')}]** {i.get('title')}: {i.get('message')}  \n_{status} — {i.get('date_added','')}_  \n`ID: {str(i['_id'])}`\n---")
    return "\n".join(lines)

def gradio_delete_knowledge(token, item_id):
    from bson import ObjectId
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    try:
        knowledge_col.delete_one({"_id": ObjectId(item_id.strip())})
        return "✅ Deleted."
    except:
        return "❌ Invalid ID."

def gradio_add_schedule(token, stype, subject_name, day_date, time_, room_loc, building):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    doc = {"type": stype, "time": time_, "created": datetime.utcnow()}
    if stype == "class":
        doc.update({"subject": subject_name, "day": day_date, "room": room_loc, "building": building})
    else:
        doc.update({"name": subject_name, "date": day_date, "location": room_loc})
    schedule_col.insert_one(doc)
    return "✅ Schedule item added!"

def gradio_list_schedule(token):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    items = list(schedule_col.find())
    if not items:
        return "No schedule items yet."
    lines = []
    for i in items:
        if i["type"] == "class":
            lines.append(f"**[class]** {i.get('subject')} — {i.get('day')} {i.get('time')}, {i.get('room')} {i.get('building','')}  \n`ID: {str(i['_id'])}`\n---")
        else:
            lines.append(f"**[event]** {i.get('name')} — {i.get('date')} {i.get('time')}, {i.get('location','')}  \n`ID: {str(i['_id'])}`\n---")
    return "\n".join(lines)

def gradio_delete_schedule(token, item_id):
    from bson import ObjectId
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    try:
        schedule_col.delete_one({"_id": ObjectId(item_id.strip())})
        return "✅ Deleted."
    except:
        return "❌ Invalid ID."

def gradio_get_prompt(token):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized.", ""
    s = settings_col.find_one({"key": "system_prompt"})
    val = s["value"] if s else ""
    return "Loaded.", val

def gradio_save_prompt(token, prompt):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    settings_col.update_one({"key": "system_prompt"}, {"$set": {"value": prompt}}, upsert=True)
    return "✅ Prompt saved!"

def gradio_get_model(token):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized.", ""
    s = settings_col.find_one({"key": "model_id"})
    return "Loaded.", s["value"] if s else MODEL_ID

def gradio_save_model(token, model_id):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    settings_col.update_one({"key": "model_id"}, {"$set": {"value": model_id}}, upsert=True)
    global hf_client
    hf_client = InferenceClient(model=model_id, token=HF_TOKEN)
    return f"✅ Model updated to {model_id}"

def gradio_list_users(token):
    user = get_user_from_token(token)
    if not user or user.get("role") != "admin":
        return "❌ Not authorized."
    items = list(users_col.find({}, {"password": 0}))
    lines = []
    for u in items:
        lines.append(f"**{u.get('username')}** — role: `{u.get('role')}` | email: {u.get('email','')}  \nCreated: {str(u.get('created',''))[:16]}\n---")
    return "\n".join(lines) if lines else "No users."

with gr.Blocks(title="CampusFlow AI Admin", theme=gr.themes.Soft()) as gradio_app:
    token_state = gr.State("")

    gr.Markdown("# 🎓 CampusFlow AI — Control Panel")

    # ── Login / Register ──
    with gr.Group(visible=True) as auth_panel:
        with gr.Tab("Login"):
            l_user = gr.Textbox(label="Username")
            l_pass = gr.Textbox(label="Password", type="password")
            l_btn  = gr.Button("Login", variant="primary")
            l_out  = gr.Textbox(label="Status", interactive=False)
        with gr.Tab("Register"):
            r_user  = gr.Textbox(label="Username")
            r_email = gr.Textbox(label="Email")
            r_pass  = gr.Textbox(label="Password", type="password")
            r_btn   = gr.Button("Register", variant="primary")
            r_out   = gr.Textbox(label="Status", interactive=False)

    # ── Admin tabs ──
    with gr.Group(visible=False) as admin_panel:
        with gr.Tab("📢 Knowledge / Announcements"):
            gr.Markdown("Add real-time info — class changes, cancellations, events, general notices.")
            k_title    = gr.Textbox(label="Title", placeholder="Physics class cancelled today")
            k_message  = gr.Textbox(label="Message", lines=3)
            k_category = gr.Dropdown(
                ["schedule_change", "event", "cancellation", "general"],
                label="Category", value="general"
            )
            k_add_btn = gr.Button("➕ Add", variant="primary")
            k_add_out = gr.Textbox(label="Status", interactive=False)
            gr.Markdown("---")
            k_list_btn = gr.Button("🔄 Refresh List")
            k_list_out = gr.Markdown()
            gr.Markdown("**Delete by ID:**")
            k_del_id  = gr.Textbox(label="Entry ID")
            k_del_btn = gr.Button("🗑️ Delete", variant="stop")
            k_del_out = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("📅 Base Schedule"):
            gr.Markdown("Manage the fixed 4-month schedule. Changes here persist until you delete them.")
            s_type    = gr.Dropdown(["class", "event"], label="Type", value="class")
            s_name    = gr.Textbox(label="Subject / Event Name")
            s_day     = gr.Textbox(label="Day / Date", placeholder="Monday or 2024-03-20")
            s_time    = gr.Textbox(label="Time", placeholder="9:00 AM")
            s_room    = gr.Textbox(label="Room / Location")
            s_building= gr.Textbox(label="Building (for classes)")
            s_add_btn = gr.Button("➕ Add", variant="primary")
            s_add_out = gr.Textbox(label="Status", interactive=False)
            gr.Markdown("---")
            s_list_btn = gr.Button("🔄 Refresh List")
            s_list_out = gr.Markdown()
            s_del_id   = gr.Textbox(label="Entry ID to Delete")
            s_del_btn  = gr.Button("🗑️ Delete", variant="stop")
            s_del_out  = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("🧠 System Prompt"):
            gr.Markdown("Override the AI's base instructions. Leave blank to use the default.")
            p_load_btn = gr.Button("Load Current Prompt")
            p_load_out = gr.Textbox(label="Status", interactive=False)
            p_text     = gr.Textbox(label="System Prompt", lines=10)
            p_save_btn = gr.Button("💾 Save Prompt", variant="primary")
            p_save_out = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("⚙️ Model"):
            gr.Markdown("Change which HF model powers the AI. Use Inference API compatible model IDs.")
            m_load_btn = gr.Button("Load Current Model")
            m_load_out = gr.Textbox(label="Status", interactive=False)
            m_id       = gr.Textbox(label="Model ID", placeholder="google/gemma-3-4b-it")
            m_save_btn = gr.Button("💾 Update Model", variant="primary")
            m_save_out = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("👥 Users"):
            gr.Markdown("View all registered users. Change roles in MongoDB Atlas directly.")
            u_list_btn = gr.Button("🔄 Load Users")
            u_list_out = gr.Markdown()

    # ── Wiring ──
    l_btn.click(gradio_login, [l_user, l_pass],
                [l_out, admin_panel, auth_panel, token_state])
    r_btn.click(gradio_register, [r_user, r_email, r_pass], r_out)

    k_add_btn.click(gradio_add_knowledge,  [token_state, k_title, k_message, k_category], k_add_out)
    k_list_btn.click(gradio_list_knowledge,[token_state], k_list_out)
    k_del_btn.click(gradio_delete_knowledge,[token_state, k_del_id], k_del_out)

    s_add_btn.click(gradio_add_schedule,   [token_state, s_type, s_name, s_day, s_time, s_room, s_building], s_add_out)
    s_list_btn.click(gradio_list_schedule, [token_state], s_list_out)
    s_del_btn.click(gradio_delete_schedule,[token_state, s_del_id], s_del_out)

    p_load_btn.click(gradio_get_prompt,  [token_state], [p_load_out, p_text])
    p_save_btn.click(gradio_save_prompt, [token_state, p_text], p_save_out)

    m_load_btn.click(gradio_get_model,  [token_state], [m_load_out, m_id])
    m_save_btn.click(gradio_save_model, [token_state, m_id], m_save_out)

    u_list_btn.click(gradio_list_users, [token_state], u_list_out)

# ─────────────────────────────────────────────
# MOUNT — Gradio at /admin, FastAPI at /api/*
# ─────────────────────────────────────────────
app = gr.mount_gradio_app(api, gradio_app, path="/admin")
