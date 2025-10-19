# 🤖 AI Assistant — Model‑First Chat with Serper Fallback + Pushover Alerts

> **Why run a local assistant?**  
> Companies and teams often need a private, auditable assistant that **doesn't leak sensitive information** to third‑party services. Local or on‑prem assistants give you control over data, compliance, and updates — critical when working with proprietary documents, customer PII, or regulated information . They also reduce latency, lower API costs, and let you apply your own security policies and monitoring.

**Key reasons to choose a local/on‑prem assistant:**
- 🔒 **Data privacy & leakage prevention** — queries and documents stay on your infrastructure, reducing risk of exposing IP or PII to external APIs.
- 🧾 **Compliance & auditability** — easier to meet regulatory requirements (audit logs, data retention policies, access controls).
- ⚙️ **Control & customization** — choose models, update prompts, and tune behavior without depending on external platform changes.
- ⏱️ **Lower latency & offline use** — runs in your network; works without internet access for critical internal apps.
- 💸 **Cost predictability** — avoid per‑request cloud API costs for high‑volume internal use.
- 🛡️ **Security integration** — integrate with your SSO, VPC, firewall rules, and logging stack.

---

A **smart, privacy‑friendly AI assistant** powered by **Ollama models** (default: `phi3:mini`) — with optional **real‑time web search (Serper)** and **push notifications (Pushover)**.  
Built using **Gradio** for an intuitive local web interface.

---

## ✨ Features

- ⚡ **Local LLM Engine:** Uses any [Ollama](https://ollama.ai) model (default `phi3:mini`), running on your machine or private server.
- 🌐 **Automatic Web Fallback:** If the model stalls for 30 s, Serper API provides live search results (optional).
- 🔒 **Privacy‑first / On‑prem friendly:** Designed to keep sensitive queries local and avoid accidental data exposure.
- 🧠 **Persistent Memory:** Saves profile and recent interactions (`agent_profile.json`, `agent_memory.jsonl`).
- 🔢 **Smart Intent Handling:** Handles greetings, arithmetic, and name intros locally — no external call required.
- 📲 **Instant Notifications:** Sends replies via **Pushover** (auto or manual push).
- 🧹 **Clean, Focused Answers:** Removes hallucinated or off‑topic text automatically.
- 🪶 **Lightweight:** CPU‑friendly and runs fully offline unless you enable web search.

---

---

## ⚙️ Environment Setup

Create a `.env` file in your project root:

```ini
MODEL=phi3:mini
API_BASE=http://localhost:11434
SERPER_API_KEY=<your_serper_api_key>
PUSHOVER_USER=<your_pushover_user_key>
PUSHOVER_TOKEN=<your_pushover_app_token>
AGENT_MEMORY_FILE=./agent_memory.jsonl
PROFILE_FILE=./agent_profile.json
SERPER_URL=https://google.serper.dev/search
GRADIO_PORT=7860
```

> 🟢 Only `MODEL` and `API_BASE` are required for local/offline use.  
> Add the Serper & Pushover keys to unlock search and notifications.


---

## 💡 Example Prompts

| 🗨️ Query | 💬 Behavior |
|-----------|-------------|
| “Hi” | Friendly greeting (remembers your name). |
| “My name is Alex.” | Saves your name for next chats. |
| “What is 25 * 4 + 6?” | Calculates instantly. |
| “Top 5 AI tools 2025” | Uses Serper search. |
| “Who is Elon Musk?” | Model answers (or falls back to web). |

---

## 🧠 How It Works

1. Detects simple intents (name, greeting, math).
2. Sends question → **Ollama model**.
3. If no model reply after 30 s → **Serper API** fallback.
4. Cleans and filters response.
5. Optionally sends via **Pushover**.

---

## 🧰 Tech Stack

| Component | Purpose |
|------------|----------|
| 🧩 **Python 3.9+** | Core runtime |
| 💬 **Gradio** | Local chat UI |
| 🧠 **Ollama** | On‑device LLM inference |
| 🌐 **Serper.dev** | Web search |
| 🔔 **Pushover** | Push notifications |
| 🗂️ **dotenv / JSONL** | Config + memory persistence |

---

## 🧑‍💻 Developer Notes

- Strict system prompt ensures factual, short, and relevant replies.
- Automatically removes “As an AI…” or unrelated mentions.
- Keeps recent context limited for speed and privacy.
- Can easily be extended with your own APIs or local models.
- Consider additional safeguards for enterprise use: input filtering, Q/A redaction, and logging with PII masking.

---

## 📜 License

**MIT License** — free for personal, educational, and research use.

---

> 🧠 *“A lightweight personal assistant — fast, focused, secure, and built for private teams.”*
