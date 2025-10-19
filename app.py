import os
import sys
import json
import time
import re
import socket
import ast
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv

try:
    import gradio as gr
except Exception:
    gr = None

load_dotenv()

# -------------------------
# Config (env)
# -------------------------
MODEL = os.getenv("MODEL", "phi3:mini")
API_BASE = os.getenv("API_BASE", "http://localhost:11434").rstrip("/")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")
PUSHOVER_USER = os.getenv("PUSHOVER_USER")
PUSHOVER_TOKEN = os.getenv("PUSHOVER_TOKEN")
AGENT_MEMORY_FILE = os.getenv("AGENT_MEMORY_FILE", "./agent_memory.jsonl")
PROFILE_FILE = os.getenv("PROFILE_FILE", "./agent_profile.json")
SERPER_URL = os.getenv("SERPER_URL", "https://google.serper.dev/search")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))

OLLAMA_TIMEOUT = 30  # seconds to wait for model before auto-falling back to Serper

# -------------------------
# TIGHT system prompt
# -------------------------
SYSTEM_PROMPT = (
    "You are a concise, factual assistant. Follow these rules strictly:\n"
    "1) Answer only what the user asked. Do NOT add unrelated facts, background, or 'as of my last update' lines unless the user asked for up-to-date web sources.\n"
    "2) If the user's input is ambiguous or fragmentary, ask a one-line clarifying question.\n"
    "3) If web search results are provided in the prompt, use them and you may include those URLs; otherwise never invent URLs.\n"
    "4) Keep answers short (one or two sentences) unless the user asks for more detail.\n"
    "5) Respond ONLY with the assistant's answer text (no internal notes, no prompt echoes).\n"
)

# CPU-friendly limits
MAX_PROMPT_CHARS = 5000
MAX_MEMORY_ENTRY_CHARS = 500
MAX_SNIPPET_CHARS = 200
CHAT_HISTORY_MAX = 80
RECENT_QUERIES_MAX = 200

# -------------------------
# Regex / heuristics
# -------------------------
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|hiya|yo|good morning|good afternoon|good evening)[\s!,.]*$", re.I)
NAME_INTRO_RE = re.compile(r"(?:my name is|i am|i'm|this is)\s+([A-Z][a-zA-Z][\w'\- ]{0,120})", re.I)
NAME_QUERY_RE = re.compile(r"^\s*(what(?:'s| is) my name|who am i|do you know my name)\s*\?*\s*$", re.I)
GREETINGS_EXAMPLES_RE = re.compile(r"(examples?|show|give).*(simple )?greet", re.I)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
AS_AI_RE = re.compile(r"\bAs an AI\b|\bI am only able\b|\bI would be happy\b", re.I)

ARITH_OPERATOR_RE = re.compile(r"[+\-*/%]")
ARITH_FULL_RE = re.compile(r"^\s*[-+()0-9.\s/*%]+$\s*$")
ARITH_RE = re.compile(r"([0-9\.\s\+\-\*\/\%\(\)]+)")

# Topics to strip automatically if unrelated (heuristic list)
UNRELATED_TOPIC_KEYWORDS = [
    "Prime Minister", "Prime minister", "Narendra Modi", "PM of India", "President of the United States",
    "president of the united states", "president", "as of my last update"
]

# -------------------------
# Files & warnings
# -------------------------
Path(AGENT_MEMORY_FILE).parent.mkdir(parents=True, exist_ok=True)
if not Path(AGENT_MEMORY_FILE).exists():
    Path(AGENT_MEMORY_FILE).write_text("")
if not Path(PROFILE_FILE).exists():
    Path(PROFILE_FILE).write_text("{}")

if not SERPER_API_KEY:
    print("Warning: SERPER_API_KEY not set. Serper calls will fail.")
if not PUSHOVER_USER or not PUSHOVER_TOKEN:
    print("Warning: PUSHOVER_USER/PUSHOVER_TOKEN not set. Pushover notifications will fail.")

# -------------------------
# Profile & memory helpers
# -------------------------
def load_profile() -> Dict[str, Any]:
    try:
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_profile(profile: Dict[str, Any]) -> None:
    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

def _truncate_text(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rstrip() + " ..."

def _last_memory_entry() -> Optional[Dict[str, Any]]:
    try:
        with open(AGENT_MEMORY_FILE, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines:
            return None
        return json.loads(lines[-1])
    except Exception:
        return None

def append_memory(role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> None:
    content = content.strip()
    content = _truncate_text(content, MAX_MEMORY_ENTRY_CHARS)
    last = _last_memory_entry()
    if last and last.get("role") == role and last.get("content") == content:
        return
    entry = {"ts": time.time(), "role": role, "content": content, "meta": meta or {}}
    with open(AGENT_MEMORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def load_memory(limit: int = 200) -> List[Dict[str, Any]]:
    out = []
    try:
        with open(AGENT_MEMORY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line.strip()))
                except Exception:
                    continue
    except FileNotFoundError:
        return []
    return out[-limit:]

def memory_snippets_for_query(query: str, k: int = 2) -> List[str]:
    mem = load_memory(200)
    qwords = set(re.findall(r"\w{3,}", query.lower()))
    scored = []
    for e in mem:
        c = e.get("content", "")
        words = set(re.findall(r"\w{3,}", c.lower()))
        score = len(qwords & words)
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    return [_truncate_text(x[1], MAX_SNIPPET_CHARS) for x in scored[:k]]

# -------------------------
# Pushover helper
# -------------------------
def send_pushover(message: str, title: Optional[str] = None) -> bool:
    if not PUSHOVER_TOKEN or not PUSHOVER_USER:
        return False
    payload = {"token": PUSHOVER_TOKEN, "user": PUSHOVER_USER, "message": message}
    if title:
        payload["title"] = title
    try:
        r = requests.post("https://api.pushover.net/1/messages.json", data=payload, timeout=10)
        r.raise_for_status()
        return True
    except Exception as e:
        print("Pushover failed:", e, file=sys.stderr)
        return False

# -------------------------
# Serper helper
# -------------------------
def search_serper(query: str, n_results: int = 6) -> Dict[str, Any]:
    if not SERPER_API_KEY:
        return {"error": "no serper api key"}
    payload = {"q": query, "num": n_results}
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    try:
        r = requests.post(SERPER_URL, headers=headers, json=payload, timeout=15)
        r.raise_for_status()
        j = r.json()
        print("[DEBUG] Serper keys:", list(j.keys()), file=sys.stderr)
        return j
    except Exception as e:
        print("[DEBUG] Serper call failed:", e, file=sys.stderr)
        return {"error": str(e)}

# -------------------------
# Ollama helper (model call)
# -------------------------
def ollama_generate(prompt: str, model: Optional[str] = None, timeout: int = OLLAMA_TIMEOUT) -> Optional[str]:
    model = model or MODEL
    url = f"{API_BASE}/api/generate"
    body = {"model": model, "prompt": prompt, "stream": False}
    try:
        r = requests.post(url, json=body, timeout=timeout)
        r.raise_for_status()
        try:
            j = r.json()
            if isinstance(j, dict):
                for key in ("response", "text", "result", "output"):
                    if key in j:
                        return j[key]
                return json.dumps(j, ensure_ascii=False)
            return str(j)
        except Exception:
            return r.text
    except Exception as e:
        print(f"[DEBUG] Ollama call failed or timed out: {e}", file=sys.stderr)
        return None

# -------------------------
# Prompt builder & Serper formatting
# -------------------------
def build_prompt(user_query: str, search_results: Optional[Dict[str, Any]] = None) -> str:
    profile = load_profile()
    name_line = f"User name: {profile['name']}\n" if profile.get("name") else ""
    mems = memory_snippets_for_query(user_query)
    mem_section = ("Relevant memories:\n" + "\n---\n".join(mems) + "\n\n") if mems else ""
    search_section = ""
    if search_results and isinstance(search_results, dict) and "error" not in search_results:
        hits = search_results.get("organic") or search_results.get("items") or search_results.get("results") or []
        snippets = []
        for hit in hits[:6]:
            title = (hit.get("title") or hit.get("serp_title") or "").strip()
            snippet = (hit.get("snippet") or hit.get("description") or hit.get("summary") or "").strip()
            link = (hit.get("link") or hit.get("url") or "").strip()
            line = "- " + (title or "(no title)")
            if snippet:
                line += f"\n  {snippet}"
            if link:
                line += f"\n  {link}"
            snippets.append(line)
        if snippets:
            search_section = "Web search results:\n" + "\n\n".join(snippets) + "\n\n"
    prompt = f"{SYSTEM_PROMPT}\n\n{name_line}{mem_section}{search_section}User question:\n{user_query}\n\nRespond ONLY with the assistant's answer text."
    if len(prompt) > MAX_PROMPT_CHARS:
        prompt = "..." + prompt[-MAX_PROMPT_CHARS:]
    return prompt

def format_search_results_directly(search_results: Dict[str, Any], user_query: str, top_n: int = 5) -> str:
    hits = search_results.get("organic") or search_results.get("items") or search_results.get("results") or []
    m = re.search(r"top\s+(\d+)", user_query, re.I)
    n = int(m.group(1)) if m else top_n
    lines = []
    count = 0
    for hit in hits:
        if count >= n:
            break
        title = (hit.get("title") or hit.get("serp_title") or "").strip()
        snippet = (hit.get("snippet") or hit.get("description") or hit.get("summary") or "").strip()
        link = (hit.get("link") or hit.get("url") or "").strip()
        entry = f"{count+1}. {title or '(no title)'}"
        if snippet:
            s = snippet if len(snippet) <= 140 else snippet[:137].rstrip() + "..."
            entry += f" — {s}"
        if link:
            entry += f" ({link})"
        lines.append(entry)
        count += 1
    if lines:
        return "\n".join(lines)
    else:
        return "I couldn't find web results — would you like me to try again?"

# -------------------------
# Arithmetic & small-intent handlers
# -------------------------
ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Constant, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd
)

def safe_eval_arithmetic(expr: str) -> Optional[str]:
    try:
        node = ast.parse(expr, mode='eval')
        for n in ast.walk(node):
            if not isinstance(n, ALLOWED_AST_NODES):
                return None
        val = eval(compile(node, '<string>', 'eval'), {"__builtins__": {}}, {})
        return str(val)
    except Exception:
        return None

def extract_arithmetic_from_text(text: str) -> Optional[str]:
    text_clean = text.replace(',', '')
    if ARITH_FULL_RE.match(text_clean):
        return safe_eval_arithmetic(text_clean)
    m = ARITH_RE.search(text_clean)
    if not m:
        return None
    candidate = m.group(1).strip()
    if not ARITH_OPERATOR_RE.search(candidate):
        return None
    return safe_eval_arithmetic(candidate)

def extract_name_from_text(text: str) -> Optional[str]:
    m = NAME_INTRO_RE.search(text or "")
    if m:
        return m.group(1).strip().strip(".,!")
    return None

def handle_small_intents(user_text: str, send_pushover_flag: bool) -> Optional[Dict[str, Any]]:
    txt = (user_text or "").strip()
    if not txt:
        return None
    # Name query
    if NAME_QUERY_RE.match(txt):
        profile = load_profile()
        reply = f"Your name is {profile['name']}." if profile.get("name") else "I don't know your name yet. Tell me by saying 'My name is <your name>'."
        append_memory("assistant", reply, meta={"intent": "name_query"})
        if send_pushover_flag:
            send_pushover(reply, title="Name lookup")
        return {"reply": reply, "used_search": False, "pushover_sent": bool(send_pushover_flag)}
    # Greeting examples
    if GREETINGS_EXAMPLES_RE.search(txt):
        reply = 'Simple greetings: "Hi", "Hello", "Hey there", "Good morning/afternoon/evening".'
        append_memory("assistant", reply, meta={"intent": "greetings_examples"})
        if send_pushover_flag:
            send_pushover(reply, title="Greeting examples")
        return {"reply": reply, "used_search": False, "pushover_sent": bool(send_pushover_flag)}
    # Arithmetic
    arith = safe_eval_arithmetic(txt) if ARITH_FULL_RE.match(txt.replace(',', '')) else None
    if arith is None:
        arith = extract_arithmetic_from_text(txt)
    if arith is not None:
        reply = arith
        append_memory("assistant", reply, meta={"intent": "arithmetic"})
        if send_pushover_flag:
            send_pushover(reply, title="Calculation")
        return {"reply": reply, "used_search": False, "pushover_sent": bool(send_pushover_flag)}
    return None

def handle_intro_and_greetings(user_text: str, send_pushover_flag: bool) -> Optional[Dict[str, Any]]:
    txt = (user_text or "").strip()
    if not txt:
        return None
    name = extract_name_from_text(txt)
    if name:
        profile = load_profile()
        profile["name"] = name
        save_profile(profile)
        reply = f"Hello, {name}! How can I assist you today?"
        append_memory("assistant", reply, meta={"greeting": True, "stored_name": name})
        if send_pushover_flag:
            send_pushover(reply, title="Assistant greeting")
        return {"reply": reply, "used_search": False, "pushover_sent": bool(send_pushover_flag)}
    if GREETING_RE.match(txt):
        profile = load_profile()
        name = profile.get("name")
        reply = f"Hello, {name} — how can I assist you today?" if name else "Hello — how can I assist you today?"
        append_memory("assistant", reply, meta={"greeting": True})
        if send_pushover_flag:
            send_pushover(reply, title="Assistant greeting")
        return {"reply": reply, "used_search": False, "pushover_sent": bool(send_pushover_flag)}
    return None

# -------------------------
# Helper: strip unrelated sentences heuristically (inline use below)
# -------------------------
def strip_unrelated_sentences(text: str, user_query: str, allowed_topics_from_search: List[str]) -> str:
    """
    Heuristic: remove sentences that mention unrelated topics in UNRELATED_TOPIC_KEYWORDS
    unless those keywords are present in the user_query or in allowed_topics_from_search (from Serper).
    """
    if not text:
        return text
    # if user explicitly asked about a topic, keep as-is
    lower_q = (user_query or "").lower()
    keep_keywords = set()
    for k in allowed_topics_from_search:
        keep_keywords.add(k.lower())
    # split into sentences (rough)
    sentences = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    kept = []
    for s in sentences:
        s_strip = s.strip()
        if not s_strip:
            continue
        # if sentence contains any unrelated keyword
        is_unrelated = False
        for kw in UNRELATED_TOPIC_KEYWORDS:
            if kw.lower() in s_strip.lower():
                # if user asked about it or it's present in allowed topics, keep; else mark unrelated
                if kw.lower() in lower_q or kw.lower() in keep_keywords:
                    is_unrelated = False
                else:
                    is_unrelated = True
                break
        if not is_unrelated:
            kept.append(s_strip)
    if not kept:
        # fallback: return original brief note asking to clarify
        return "I don't have a short, confident answer — would you like me to search the web?"
    return " ".join(kept)

# -------------------------
# Main flow: model-first (unless user asked Serper), fallback to Serper after timeout
# -------------------------
def answer_query(user_query: str, use_serper_checkbox: bool, auto_pushover: bool) -> Dict[str, Any]:
    q = (user_query or "").strip()
    if not q:
        return {"reply": "Please type a question.", "used_search": False, "pushover_sent": False}

    # deterministic handlers
    small = handle_small_intents(q, auto_pushover)
    if small is not None:
        append_memory("user", q)
        return small
    pre = handle_intro_and_greetings(q, auto_pushover)
    if pre is not None:
        append_memory("user", q)
        return pre

    append_memory("user", q)

    # If user checked Serper: fetch first and include in prompt
    search_results = None
    if use_serper_checkbox:
        search_results = search_serper(q, n_results=6)
        if isinstance(search_results, dict) and "error" in search_results:
            err = f"Web search failed: {search_results.get('error')}"
            append_memory("assistant", err, meta={"error": "serper_failed"})
            return {"reply": err, "used_search": False, "pushover_sent": False}

    prompt = build_prompt(q, search_results=search_results)
    assistant_text = ollama_generate(prompt, timeout=OLLAMA_TIMEOUT)

    # If model returned text, post-process to remove unrelated sentences unless user asked about them or search was used
    if assistant_text:
        # build allowed topics list from search results titles/snippets if search provided
        allowed_topics = []
        if search_results and isinstance(search_results, dict) and "error" not in search_results:
            hits = search_results.get("organic") or search_results.get("items") or search_results.get("results") or []
            for h in hits[:6]:
                t = (h.get("title") or h.get("serp_title") or "")
                allowed_topics.append(t)
                sn = (h.get("snippet") or h.get("description") or h.get("summary") or "")
                allowed_topics.append(sn)
        cleaned = assistant_text
        # remove "As an AI" boilerplate if present and user did not request web
        if not use_serper_checkbox:
            cleaned = AS_AI_RE.sub("", cleaned)
        # strip unrelated sentences
        cleaned = strip_unrelated_sentences(cleaned, q, allowed_topics)
        cleaned = _truncate_text(cleaned, 4000)
        append_memory("assistant", cleaned, meta={"used_search": bool(search_results), "model_used": True})
        pushover_sent = False
        if auto_pushover:
            pushover_sent = send_pushover(cleaned, title=(q[:120] if q else "Assistant reply"))
        return {"reply": cleaned, "used_search": bool(search_results), "pushover_sent": pushover_sent}

    # MODEL TIMED OUT -> Serper fallback (call Serper if not already fetched)
    serper_results = search_results or search_serper(q, n_results=6)
    if isinstance(serper_results, dict) and "error" in serper_results:
        err = f"Web search failed: {serper_results.get('error')}"
        append_memory("assistant", err, meta={"error": "serper_failed"})
        return {"reply": err, "used_search": False, "pushover_sent": False}

    serper_summary = format_search_results_directly(serper_results, q, top_n=5)
    reply = "Using Serper because the model did not respond within 30 seconds:\n\n" + serper_summary
    append_memory("assistant", reply, meta={"used_search": True, "model_used": False, "fallback": True})
    pushover_sent = False
    if auto_pushover:
        pushover_sent = send_pushover(reply, title=(q[:120] if q else "Serper fallback reply"))
    return {"reply": reply, "used_search": True, "pushover_sent": pushover_sent}

# -------------------------
# UI handlers: push last reply
# -------------------------
def push_last_reply(history: List[Dict[str, str]]) -> str:
    if not history:
        return "No messages to push."
    for item in reversed(history):
        if item.get("role") == "assistant" and item.get("content", "").strip():
            ok = send_pushover(item["content"], title="Manual push — assistant reply")
            return "Pushover sent." if ok else "Pushover failed (check credentials)."
    return "No assistant reply found to push."

# -------------------------
# Gradio wiring
# -------------------------
def gradio_submit(user_text: str, serper_checkbox: bool, auto_pushover_checkbox: bool, history: List[Dict[str, str]], recent_queries: List[str]):
    if not user_text or not user_text.strip():
        recent_text = "\n".join(recent_queries[-20:]) if recent_queries else ""
        return history or [], "Please type a question.", recent_text

    res = answer_query(user_text.strip(), use_serper_checkbox=serper_checkbox, auto_pushover=auto_pushover_checkbox)
    reply = res["reply"]
    used_search = res["used_search"]
    pushover_sent = res["pushover_sent"]

    history = history or []
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})
    history = history[-CHAT_HISTORY_MAX:]

    recent_queries = recent_queries or []
    recent_queries.append(user_text.strip())
    recent_queries = recent_queries[-RECENT_QUERIES_MAX:]

    status = f"Used web search: {used_search}. Pushover sent (auto): {pushover_sent}."
    recent_text = "\n".join(recent_queries[-20:])
    return history, status, recent_text

def gradio_push_last(history: List[Dict[str, str]]):
    msg = push_last_reply(history or [])
    return msg

def create_ui():
    if gr is None:
        raise RuntimeError("Gradio is not installed. Run `pip install gradio`.")
    with gr.Blocks(title="phi3:mini + Serper + Pushover (strict replies)") as demo:
        gr.Markdown("# Assistant — model-first, Serper fallback after 30s (no unrelated facts)")
        with gr.Row():
            with gr.Column(scale=3):
                txt = gr.Textbox(lines=3, label="Your question", placeholder="Type your question here...")
                serper_checkbox = gr.Checkbox(value=False, label="Use Serper (web search) for this query (click to enable)")
                auto_pushover_checkbox = gr.Checkbox(value=False, label="Automatically send Pushover for this reply")
                submit = gr.Button("Send")
                status = gr.Textbox(value="", label="Status", interactive=False)
                recent_queries_box = gr.Textbox(value="", label="Recent queries (latest at bottom)", interactive=False, lines=10)
                gr.Markdown("**Push options:**")
                push_last_btn = gr.Button("Push last reply (send Pushover manually)")
                push_last_status = gr.Textbox(value="", label="Push status", interactive=False)
                profile = load_profile()
                detected = profile.get("name", "")
                if detected:
                    gr.Markdown(f"**Detected name:** {detected}")
            with gr.Column(scale=4):
                chatbot = gr.Chatbot(label="Conversation", type="messages")

        state = gr.State([])            # history
        recent_state = gr.State([])     # recent queries

        submit.click(
            fn=gradio_submit,
            inputs=[txt, serper_checkbox, auto_pushover_checkbox, state, recent_state],
            outputs=[chatbot, status, recent_queries_box],
        )
        txt.submit(
            fn=gradio_submit,
            inputs=[txt, serper_checkbox, auto_pushover_checkbox, state, recent_state],
            outputs=[chatbot, status, recent_queries_box],
        )
        push_last_btn.click(
            fn=gradio_push_last,
            inputs=[state],
            outputs=[push_last_status],
        )

    return demo

# -------------------------
# Utility: find free port
# -------------------------
def find_free_port(preferred: int = 7860) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    try:
        demo = create_ui()
    except Exception as e:
        print("Failed to start Gradio UI:", e, file=sys.stderr)
        sys.exit(1)
    port = find_free_port(GRADIO_PORT)
    print(f"Launching Gradio on port {port}...")
    demo.launch(server_name="127.0.0.1", server_port=port, share=False)
