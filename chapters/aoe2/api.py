"""
GetWololo API — FastAPI backend for chapter generation.

Endpoints:
  POST /convert    — Generate description + chapters from YouTube URL + optional replay
  POST /revise     — Revise previous output with user feedback
  GET  /health     — Health check

Run:
  uvicorn api:app --reload --port 8000

Requires:
  pip install fastapi uvicorn python-multipart anthropic
  pip install git+https://github.com/AoEInsights/mgz-fast.git
"""
import os
import sys
import json
import tempfile
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chapters.aoe2.chapter_agent import (
    parse_vtt,
    build_replay_context,
    build_agent_prompt,
)

app = FastAPI(title="GetWololo API", version="0.1.0")

# Serve frontend
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "getwololo.html"))

@app.get("/monastery_bg.png")
async def serve_bg():
    return FileResponse(os.path.join(FRONTEND_DIR, "monastery_bg.png"))

@app.get("/logo.png")
async def serve_logo():
    return FileResponse(os.path.join(FRONTEND_DIR, "logo.png"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store for revisions (swap for Redis/DB in production)
sessions = {}

# YouTube auth module (lazy import to avoid crash if google libs not installed)
yt_auth = None
try:
    from chapters.aoe2.youtube_auth import (
        get_auth_url, handle_callback, is_authenticated,
        push_description, scan_channel, extract_video_id,
    )
    yt_auth = True
except ImportError:
    pass

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    try:
        from pipeline.config import ANTHROPIC_API_KEY as _key
        ANTHROPIC_API_KEY = _key
    except ImportError:
        pass

TEMP_DIR = Path(tempfile.gettempdir()) / "getwololo"
TEMP_DIR.mkdir(exist_ok=True)


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def download_captions(youtube_url: str, lang: str = "en") -> str:
    """Download auto-generated captions via yt-dlp. Returns path to VTT file."""
    out_id = str(uuid.uuid4())[:8]
    out_path = TEMP_DIR / f"captions_{out_id}"

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--write-auto-sub",
        "--sub-lang", lang,
        "--skip-download",
        "-o", str(out_path),
        youtube_url,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    if result.returncode != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download captions: {result.stderr[:500]}"
        )

    # Find the VTT file (yt-dlp appends .lang.vtt)
    vtt_files = list(TEMP_DIR.glob(f"captions_{out_id}*.vtt"))
    if not vtt_files:
        raise HTTPException(
            status_code=400,
            detail="No captions found for this video. It may not have auto-generated subtitles."
        )

    return str(vtt_files[0])


def call_sonnet(system: str, user_msg: str) -> str:
    """Call Anthropic Sonnet API."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY not configured"
        )

    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )

    return response.content[0].text


def append_footer(result: str, footer: str) -> str:
    """Insert footer between description and chapters."""
    if not footer or not footer.strip():
        return result

    footer = footer.strip()

    if "CHAPTERS:" in result:
        desc_part, chapters_part = result.split("CHAPTERS:", 1)
        return desc_part.rstrip() + "\n\n" + footer + "\n\nCHAPTERS:" + chapters_part
    else:
        return result + "\n\n" + footer


# -------------------------------------------------------------------
# Models
# -------------------------------------------------------------------
class ConvertResponse(BaseModel):
    session_id: str
    description: str
    chapters: str
    raw: str
    strategy_detected: Optional[str] = None
    confidence: Optional[float] = None


class ReviseRequest(BaseModel):
    session_id: str
    feedback: str


class ReviseResponse(BaseModel):
    session_id: str
    description: str
    chapters: str
    raw: str


# -------------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "service": "getwololo"}


@app.post("/convert", response_model=ConvertResponse)
async def convert(
    youtube_url: str = Form(...),
    language: str = Form("en"),
    player: str = Form("pooplord"),
    description_footer: str = Form(""),
    replay_file: Optional[UploadFile] = File(None),
    game_duration: Optional[int] = Form(None),
):
    """
    Generate description + chapters from a YouTube URL.

    - youtube_url: Required. The YouTube video URL.
    - language: 'en' or 'es'. Default 'en'.
    - player: Channel owner name for POV framing. Default 'pooplord'.
    - description_footer: Optional text appended to description (community links, hashtags).
    - replay_file: Optional .aoe2record file for game intelligence.
    - game_duration: Optional game duration in seconds for timing accuracy.
    """

    # 0. Require authentication
    if yt_auth and not is_authenticated():
        raise HTTPException(status_code=401, detail="Connect your YouTube account first")

    # 1. Download captions
    vtt_path = download_captions(youtube_url, lang=language)
    captions = parse_vtt(vtt_path)

    if not captions:
        raise HTTPException(status_code=400, detail="No usable captions found in video.")

    # 2. Parse replay if provided
    replay_context = None
    strategy_name = None
    confidence = None

    if replay_file:
        replay_path = TEMP_DIR / f"replay_{uuid.uuid4().hex[:8]}.aoe2record"
        with open(replay_path, "wb") as f:
            content = await replay_file.read()
            f.write(content)

        try:
            replay_context = build_replay_context(str(replay_path), game_duration=game_duration)

            if replay_context.get("strategies_detected"):
                top = replay_context["strategies_detected"][0]
                strategy_name = top["strategy"]
                confidence = top["confidence"]
        except Exception as e:
            # Replay parsing failed — continue without it
            replay_context = None

        # Clean up
        try:
            os.unlink(replay_path)
        except OSError:
            pass

    # 3. Build prompt and call Sonnet
    system, user_msg = build_agent_prompt(
        replay_context or {},
        captions,
        channel_player=player,
    )

    raw_result = call_sonnet(system, user_msg)

    # 4. Append footer
    raw_result = append_footer(raw_result, description_footer)

    # 5. Parse result into description + chapters
    description = ""
    chapters = ""

    if "CHAPTERS:" in raw_result:
        parts = raw_result.split("CHAPTERS:", 1)
        description = parts[0].replace("DESCRIPTION:", "").strip()
        chapters = parts[1].strip()
    else:
        description = raw_result

    # 6. Store session for revisions
    session_id = str(uuid.uuid4())[:12]
    sessions[session_id] = {
        "system": system,
        "user_msg": user_msg,
        "result": raw_result,
        "footer": description_footer,
        "history": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": raw_result},
        ],
    }

    # 7. Clean up VTT
    try:
        os.unlink(vtt_path)
    except OSError:
        pass

    return ConvertResponse(
        session_id=session_id,
        description=description,
        chapters=chapters,
        raw=raw_result,
        strategy_detected=strategy_name,
        confidence=confidence,
    )


@app.post("/revise", response_model=ReviseResponse)
async def revise(req: ReviseRequest):
    """
    Revise a previous conversion with user feedback.

    - session_id: From the /convert response.
    - feedback: User's revision request (e.g. 'remove the politics section').
    """

    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Convert again first.")

    # Add user feedback to conversation history
    session["history"].append({
        "role": "user",
        "content": f"Please revise the output based on this feedback: {req.feedback}"
    })

    # Call Sonnet with full conversation history
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")

    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        system=session["system"],
        messages=session["history"],
    )

    raw_result = response.content[0].text

    # Append footer
    raw_result = append_footer(raw_result, session["footer"])

    # Update session history
    session["history"].append({"role": "assistant", "content": raw_result})
    session["result"] = raw_result

    # Parse
    description = ""
    chapters = ""
    if "CHAPTERS:" in raw_result:
        parts = raw_result.split("CHAPTERS:", 1)
        description = parts[0].replace("DESCRIPTION:", "").strip()
        chapters = parts[1].strip()
    else:
        description = raw_result

    return ReviseResponse(
        session_id=req.session_id,
        description=description,
        chapters=chapters,
        raw=raw_result,
    )


# -------------------------------------------------------------------
# YouTube OAuth
# -------------------------------------------------------------------
@app.get("/auth/status")
async def auth_status():
    """Check if user has connected their YouTube account."""
    if not yt_auth:
        return {"authenticated": False, "error": "Google libraries not installed"}
    return {"authenticated": is_authenticated()}


@app.get("/auth/youtube")
async def auth_youtube():
    """Redirect user to Google OAuth consent screen."""
    if not yt_auth:
        raise HTTPException(status_code=500, detail="Google libraries not installed. Run: pip install google-auth google-auth-oauthlib google-api-python-client")

    url = get_auth_url()
    return RedirectResponse(url)


@app.get("/auth/youtube/callback")
async def auth_youtube_callback(state: str, code: str):
    """Handle Google OAuth callback after user consents."""
    if not yt_auth:
        raise HTTPException(status_code=500, detail="Google libraries not installed")

    try:
        result = handle_callback(state, code)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"=== OAUTH CALLBACK ERROR ===\n{tb}")
        raise HTTPException(status_code=500, detail=f"OAuth failed: {type(e).__name__}: {str(e)}")

    # Redirect back to frontend with success
    return RedirectResponse("/?auth=success&channel=" + result.get("channel_name", ""))


# -------------------------------------------------------------------
# YouTube Push
# -------------------------------------------------------------------
class PushRequest(BaseModel):
    youtube_url: str
    description: str
    chapters: str


@app.post("/push")
async def push_to_youtube(req: PushRequest):
    """Push generated description + chapters to a YouTube video."""
    if not yt_auth:
        raise HTTPException(status_code=500, detail="Google libraries not installed")

    if not is_authenticated():
        raise HTTPException(status_code=401, detail="Connect your YouTube account first")

    video_id = extract_video_id(req.youtube_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Could not extract video ID from URL")

    # Combine description + chapters
    full_description = req.description.strip() + "\n\n" + req.chapters.strip()

    try:
        result = push_description(video_id, full_description)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"YouTube push failed: {str(e)}")

    return result


# -------------------------------------------------------------------
# Channel Scan (Herbal Medicine)
# -------------------------------------------------------------------
@app.get("/scan")
async def channel_scan():
    """Scan connected YouTube channel for videos needing chapters."""
    if not yt_auth:
        raise HTTPException(status_code=500, detail="Google libraries not installed")

    if not is_authenticated():
        raise HTTPException(status_code=401, detail="Connect your YouTube account first")

    try:
        result = scan_channel()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Channel scan failed: {str(e)}")

    return result


# -------------------------------------------------------------------
# Run
# -------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
