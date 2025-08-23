# tools/ai_brain.py
# Run from VS Code: Right-click this file in Explorer → "Run Python File"

import os
from pathlib import Path
import re
from typing import List, Tuple

from dotenv import load_dotenv
import google.generativeai as genai

# =========================================================
# 0) ENV + SETUP (VS CODE FRIENDLY)
# - Always load .env from project root (one level above /tools)
# - Print clear debug info so we know what's happening
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SCRIPTS_DIR.mkdir(exist_ok=True)

print("DEBUG: Project root =", PROJECT_ROOT)
print("DEBUG: Expecting .env at =", ENV_PATH)

# Load .env explicitly from root
load_dotenv(dotenv_path=ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print("DEBUG: GEMINI_API_KEY loaded? ->", "YES" if GEMINI_API_KEY else "NO")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "❌ GEMINI_API_KEY is missing.\n"
        "Fix:\n"
        "1) In VS Code Explorer, right‑click project root → New File → .env\n"
        "2) Put exactly one line (no quotes/spaces):\n"
        "   GEMINI_API_KEY=your_real_key_here\n"
        "3) Save .env, then re-run this script from VS Code (Right‑click → Run Python File)."
    )

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
MODEL_ID = "gemini-1.5-flash"
model = genai.GenerativeModel(MODEL_ID)

# =========================================================
# 1) HELPERS
# =========================================================
def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s+", "_", text)
    return text[:60] or "untitled"

def prompt_gemini(prompt: str) -> str:
    """Safe wrapper around Gemini call."""
    resp = model.generate_content(prompt)
    # google-generativeai returns a response with .text
    return (resp.text or "").strip()

def parse_lines(blob: str) -> List[str]:
    lines = []
    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        # remove bullets/numbers if present
        line = re.sub(r"^(\d+[\).\s-]+|[-•]\s*)", "", line)
        lines.append(line)
    return lines

# =========================================================
# 2) CONTENT LOGIC
# =========================================================
def generate_ideas(niche: str, n: int = 5) -> List[str]:
    prompt = f"""
You are an expert reel, tiktok, short form video content creator and teacher.

Task: Generate {n} scroll-stopping, curiosity-driven short-form video ideas for the niche: "{niche}".

Rules:
- <= 1 sentence per idea.
- Be specific. Avoid generic fluff.
- Use emotional triggers and open loops.
- Keep language simple (12-year-old can understand,

Output: A plain list of {n} distinct ideas.
"""
    ideas_blob = prompt_gemini(prompt)
    ideas = parse_lines(ideas_blob)
    return ideas[:n] if ideas else []

def generate_script(niche: str, idea: str) -> str:
    prompt = f"""
You are a professional short video script writer for viral YouTube Shorts/Reels/TikToks.

Niche: {niche}
Chosen Video Idea: {idea}

Write a complete script using this structure and rules:

Sections (exactly these headings):
Hook:
Intro:
CTA:

SECTION RULES
- Hook: max 2 lines. Use one of: direct hook, controversy hook, or negative hook.
  * No greetings like "hi guys". Create an information gap asap.
- Intro: set context, promise the value, create an open loop.
- Body: deliver the core info with simple language, storytelling, examples, and (if relevant) stats.
  * Stay on-topic. Make it dense but clear. Avoid filler.
- CTA: strictly <= 1 short sentence.".

STYLE RULES
- Human, conversational, empathetic, a bit playful.
- Short sentences. No complex words. No "welcome back", "folks", "embarking".
- Write so a 12-year-old understands.
- Engagement over formality.
- Remember most of these people are recording front facing or mobile videos at home stationary so guide them on at home setups

Output exactly with the headings:
Shot 1 - shot 2 - shot 3 """
    return prompt_gemini(prompt)

def generate_shot_advice(script_text: str) -> str:
    prompt = f"""
Read the script below and produce practical shot guidance for each section.

SCRIPT:
{script_text}

OUTPUT FORMAT (use these exact headings):
Scene Plan:
- Scene 1 [Hook]: <camera framing + movement/action (eg.open a jar of candy while reading line 1 to connect to the theme of sugar being bad) + composition + background + lighting + performance tip>
- Scene 2 [Line 1]: <...>
- Scene 3 [Line 2]: <...>
- Scene 4 [CTA]: <...>

General Tips:
- <lighting/eye-line/framing/pacing notes suitable for beginners>
"""
    return prompt_gemini(prompt)

def review_or_edit(initial_text: str, label: str) -> str:
    """
    Minimal in-app review: show the text and let user accept or paste a quick replacement.
    Keeps you in VS Code Run mode without fiddling with editors.
    """
    print(f"\n--- {label} ---\n")
    print(initial_text)
    print("\nIf you want to edit, paste your revised text below.")
    print("(Leave blank and press Enter to keep as-is.)")
    edited = input("\nYour edit (optional): ").strip()
    return edited if edited else initial_text

def save_package(niche: str, idea: str, script_text: str, shots_text: str) -> Path:
    slug = slugify(f"{niche}_{idea}")
    path = SCRIPTS_DIR / f"{slug}.md"
    content = [
        f"# {idea}",
        f"_Niche: {niche}_",
        "",
        "## Script",
        script_text,
        "",
        "## Shot Advice",
        shots_text,
        "",
        "> Ready to shoot? Open your camera + teleprompter tool."
    ]
    path.write_text("\n".join(content), encoding="utf-8")
    return path

# =========================================================
# 3) MAIN FLOW (RUN THIS FROM VS CODE)
# =========================================================
def main():
    print("\n🎬 Creator Copilot — AI Brain (Gemini)\n")

    # Step 1) Niche (pick once)
    niche = input("Enter your niche (e.g., Personal Transformation): ").strip()
    if not niche:
        print("❌ Niche is required.")
        return

    # Step 2) Ideas
    print("\nGenerating ideas...")
    ideas = generate_ideas(niche, n=5)
    if not ideas:
        print("❌ No ideas returned. Check API key/connection and try again.")
        return

    print("\n=== Suggested Ideas ===")
    for i, idea in enumerate(ideas, 1):
        print(f"{i}. {idea}")

    choice = input("\nPick an idea number or type your own idea: ").strip()
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(ideas):
            selected_idea = ideas[idx - 1]
        else:
            print("❌ Invalid number. Exiting.")
            return
    else:
        selected_idea = choice if choice else ideas[0]  # default to first suggestion

    print(f"\nSelected Idea: {selected_idea}")

    # Step 3) Script
    print("\nGenerating script...")
    script_text = generate_script(niche, selected_idea)
    script_text = review_or_edit(script_text, "Script")

    # Step 4) Shot Advice
    print("\nGenerating shot advice...")
    shots_text = generate_shot_advice(script_text)
    shots_text = review_or_edit(shots_text, "Shot Advice")

    # Step 5) Save
    saved_path = save_package(niche, selected_idea, script_text, shots_text)
    print(f"\n✅ Saved plan to: {saved_path}")

    # Step 6) Ready to shoot?
    go = input("\nReady to shoot? (y/n): ").strip().lower()
    if go == "y":
        print("\n👉 Launch your camera/teleprompter script from VS Code when ready.")
        # Example hook (uncomment & point to your script if you have it):
        # os.system(f'python "{PROJECT_ROOT / "tools" / "cam_framing_pro.py"}"')
    else:
        print("\n👍 No problem. You can re-run this anytime.")

if __name__ == "__main__":
    main()