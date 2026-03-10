---
title: CampusFlow AI
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# CampusFlow AI

AI assistant for CampusFlow — answers student questions about class schedules, rooms, and campus events.

## Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/admin` | GET | Admin control panel (browser UI) |
| `/api/register` | POST | Register new account |
| `/api/login` | POST | Login, get token |
| `/api/logout` | POST | Logout |
| `/api/chat` | POST | Chat with AI (public) |
| `/api/knowledge` | GET/POST | Manage announcements (admin) |
| `/api/knowledge/{id}` | DELETE | Delete entry (admin) |
| `/api/knowledge/{id}/toggle` | PATCH | Toggle active state (admin) |
| `/api/schedule` | GET/POST | Manage base schedule (admin) |
| `/api/schedule/{id}` | DELETE | Delete schedule item (admin) |
| `/api/settings/prompt` | GET/POST | AI system prompt (admin) |
| `/api/settings/model` | GET/POST | Switch AI model (admin) |
| `/api/users` | GET | List users (admin) |
| `/api/health` | GET | Health check |

## Environment Variables (Secrets)

Set these in HF Space Settings → Secrets:

- `MONGO_URI` — your MongoDB connection string
- `HF_TOKEN` — your Hugging Face API token
- `MODEL_ID` — (optional) default: `google/gemma-3-4b-it`

## Chat API — Frontend Integration

```js
const res = await fetch("https://XDR-SAM-campusflow-ai.hf.space/api/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    message: "What class do I have on Monday?",
    history: []   // array of { user, bot } turns
  })
});
const data = await res.json();
console.log(data.reply);
```

## Admin Flow

1. Go to `/admin`
2. Register your account
3. In MongoDB Atlas, manually set your user's `role` to `"admin"`
4. Login again — you now have full control
