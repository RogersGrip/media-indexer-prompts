import hashlib
import importlib
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
genai = importlib.import_module("google.generativeai")
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))

# Models
GEMINI_FAST = os.getenv("GEMINI_FAST_MODEL", "gemini-2.0-flash-exp") # Flash is cheapest/fastest
GEMINI_STRICT = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-1.5-pro")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_FAST = os.getenv("OLLAMA_FAST", "phi3:mini")  # Very fast local model
OLLAMA_STRICT = os.getenv("OLLAMA_STRICT", "mistral:latest")

# Files
INPUT_MD = os.getenv("INPUT_MD", "AI-Media.md")
OUTPUT_MD = os.getenv("OUTPUT_MD", "compressed_context.md")
CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache"))
CACHE_DIR.mkdir(exist_ok=True)
PROGRESS_FILE = Path(os.getenv("PROGRESS_FILE", "progress.json"))

# Toggles
MERGE_THRESHOLD = int(os.getenv("MERGE_THRESHOLD", "1500")) # Bigger chunks = less repetition
MAX_CHUNK_CHARS = 12000 # Increased for larger context windows of modern models
TEMPERATURE = 0.1
BASE_COOLDOWN = 1.0

gemini_blocked_until = 0.0

# --- UTILITIES ---

def prune_code_blocks(text, max_lines=15):
    """
    detects code blocks. If they are longer than max_lines, 
    truncates the middle to save tokens but keeps the signature/return logic.
    """
    def replacer(match):
        full_block = match.group(0)
        lines = full_block.splitlines()
        # Header (```python) + Footer (```) + Content
        if len(lines) <= max_lines + 2: 
            return full_block
        
        keep = max_lines // 2
        # Keep top lines (imports/definitions) and bottom lines (return statements)
        new_block = (
            lines[:keep+1] + 
            [f"\n# ... [SNIPPED {len(lines) - (max_lines+2)} LINES OF IMPL DETAILS] ...\n"] + 
            lines[-keep:]
        )
        return "\n".join(new_block)

    # Regex matches ```...``` blocks (dotall)
    return re.sub(r"```.*?```", replacer, text, flags=re.S)

def cache_key(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

def load_cache(key):
    p = CACHE_DIR / key
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None

def save_cache(key, value):
    (CACHE_DIR / key).write_text(value, encoding="utf-8")

def split_by_heading(md):
    """Splits markdown by H1/H2/H3, grouping sub-content."""
    sections = []
    current_title = "Intro"
    buffer = []
    
    for line in md.splitlines():
        # Detect headers #, ##, ###
        if re.match(r"^#{1,3}\s+", line):
            if buffer:
                sections.append((current_title, "\n".join(buffer)))
                buffer = []
            current_title = line.strip().lstrip("#").strip()
        else:
            buffer.append(line)
    
    if buffer:
        sections.append((current_title, "\n".join(buffer)))
    return sections

def merge_small_sections(sections):
    merged = []
    buf_title = None
    buf_content = ""
    
    for title, content in sections:
        # If buffer is empty, start new
        if not buf_title:
            buf_title = title
            buf_content = content
        else:
            # Check if adding this makes it too big
            if len(buf_content) + len(content) < MERGE_THRESHOLD:
                buf_content += f"\n\n## {title}\n{content}"
            else:
                merged.append((buf_title, buf_content))
                buf_title = title
                buf_content = content
                
    if buf_title:
        merged.append((buf_title, buf_content))
    return merged

def validate_output(text):
    # Minimal validation: Must have a bullet point and not be empty
    if len(text) < 50: 
        return False
    if "-" not in text and "*" not in text:
        return False
    return True

# --- LLM INTERFACE ---

def gemini_call(model, prompt):
    m = genai.GenerativeModel(model)
    # safety settings set to block nothing to avoid false positives on code
    r = m.generate_content(prompt, safety_settings={
        'HARM_CATEGORY_HARASSMENT': 'BLOCK_NONE',
        'HARM_CATEGORY_HATE_SPEECH': 'BLOCK_NONE',
        'HARM_CATEGORY_SEXUALLY_EXPLICIT': 'BLOCK_NONE',
        'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE',
    })
    return r.text.strip()

def ollama_call(model, prompt):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": TEMPERATURE, "num_ctx": 4096},
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["response"].strip()
    except Exception as e:
        print(f"Ollama Error: {e}")
        return None

def safe_llm_call(prompt, fast=True):
    global gemini_blocked_until
    now = time.time()

    # 1. Try Gemini (if not rate limited)
    if now >= gemini_blocked_until:
        try:
            model = GEMINI_FAST if fast else GEMINI_STRICT
            print(f"  → Gemini ({model})")
            out = gemini_call(model, prompt)
            if validate_output(out): 
                return out
        except Exception as e:
            msg = str(e)
            if "429" in msg or "quota" in msg:
                gemini_blocked_until = time.time() + 60
                print("  ⚠ Gemini 429 - Cooling down 60s")
            else:
                print(f"  ⚠ Gemini Error: {msg}")

    # 2. Try Ollama Fast
    print(f"  → Ollama ({OLLAMA_FAST})")
    out = ollama_call(OLLAMA_FAST, prompt)
    if out and validate_output(out): 
        return out

    # 3. Try Ollama Strict (Last Resort)
    print("  → Ollama Strict Retry")
    out = ollama_call(OLLAMA_STRICT, prompt)
    return out if out else " [ERROR: Could not summarize chunk]"

# --- PROMPTING ---

def distill_prompt(title, content):
    return f"""
ROLE: Technical Documentation Compressor.
GOAL: Compress code and text into high-density tokens for context windows.

INPUT CONTEXT: Section "{title}" containing code/text.

INSTRUCTIONS:
1. TELEGRAPHIC STYLE: Drop articles (a, an, the). Use sentence fragments. Be extremely concise.
2. CODE ANALYSIS: Do NOT copy code. Extract the *logic*, *data structures*, and *intent*.
   - Instead of: "The function calculates X by doing Y..."
   - Write: "Logic: Calculates X using Y algorithm. Returns Dict."
3. FORMAT: Use Markdown bullet points only.
4. HEADERS: Only use the headers below IF relevant. If a section is empty, omit the header.

REQUIRED OUTPUT STRUCTURE:

### {title}
* **Core Logic**: (What the code/text actually performs)
* **Key Decisions**: (Why it was built this way)
* **Tech Stack/Libs**: (Libraries or patterns used, e.g., 'Uses BS4, asyncio')
* **Open Issues**: (TODOs, bugs, hacks mentioned)

INPUT TEXT:
{content}
"""

# --- MAIN ---

def main():
    print(f"🚀 Starting Compression on {INPUT_MD}")
    
    # Read & Preprocess
    raw_md = Path(INPUT_MD).read_text(encoding="utf-8", errors="replace")
    
    # 1. Prune Code (Save input tokens)
    processed_md = prune_code_blocks(raw_md, max_lines=20)
    
    # 2. Structure
    sections = merge_small_sections(split_by_heading(processed_md))
    total = len(sections)
    
    distilled_outputs = []
    
    print(f"ℹ️  Found {total} logical sections to process.")

    for idx, (title, content) in enumerate(sections, 1):
        # Cache check
        key = cache_key(title + content)
        cached = load_cache(key)
        
        if cached:
            print(f"[{idx}/{total}] 🟢 Cached: {title}")
            distilled_outputs.append(cached)
            continue
            
        print(f"[{idx}/{total}] 🟡 Processing: {title} ({len(content)} chars)")
        
        # Call LLM
        summary = safe_llm_call(distill_prompt(title, content), fast=True)
        
        save_cache(key, summary)
        distilled_outputs.append(summary)
        
        time.sleep(BASE_COOLDOWN) # Respect rate limits

    # Final Output
    final_md = "# Compressed Project Context\n\n> Auto-generated summary of code logic.\n\n" + "\n\n".join(distilled_outputs)
    
    Path(OUTPUT_MD).write_text(final_md, encoding="utf-8")
    print(f"✅ DONE. Saved to {OUTPUT_MD}")
    print(f"Original size: {len(raw_md)} chars")
    print(f"Compressed size: {len(final_md)} chars")

if __name__ == "__main__":
    main()