"""
GetWololo YouTube OAuth — handles Google OAuth2 flow and YouTube API calls.

Requires:
  pip install google-auth google-auth-oauthlib google-api-python-client

Setup:
  1. Create Web Application OAuth client in Google Cloud Console
  2. Set redirect URI to http://localhost:8000/auth/youtube/callback
  3. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in environment or config
"""
import os
os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
import json
from pathlib import Path
from typing import Optional

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

# -------------------------------------------------------------------
# Config — set these via environment variables or pipeline/config.py
# -------------------------------------------------------------------
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/youtube/callback")

if not GOOGLE_CLIENT_ID:
    try:
        from pipeline.config import GOOGLE_CLIENT_ID as _gid, GOOGLE_CLIENT_SECRET as _gsec
        GOOGLE_CLIENT_ID = _gid
        GOOGLE_CLIENT_SECRET = _gsec
    except (ImportError, AttributeError):
        pass

SCOPES = [
    "https://www.googleapis.com/auth/youtube.force-ssl",  # Read + write video metadata
]

# Token storage (file-based for dev, swap for DB in production)
TOKEN_DIR = Path(__file__).parent / "tokens"
TOKEN_DIR.mkdir(exist_ok=True)


def _client_config():
    """Build OAuth client config dict."""
    return {
        "web": {
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [REDIRECT_URI],
        }
    }


def _token_path(user_id: str) -> Path:
    """Path to stored token file for a user."""
    return TOKEN_DIR / f"{user_id}.json"


# -------------------------------------------------------------------
# OAuth Flow
# -------------------------------------------------------------------
def get_auth_url(user_id: str = "default") -> str:
    """
    Generate the Google OAuth consent URL.
    Returns the URL the user should be redirected to.
    """
    flow = Flow.from_client_config(
        _client_config(),
        scopes=SCOPES,
        redirect_uri=REDIRECT_URI,
    )

    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )

    # Persist code verifier so it survives server restarts
    verifier_file = TOKEN_DIR / f"verifier_{state}.json"
    with open(verifier_file, "w") as f:
        json.dump({"code_verifier": flow.code_verifier, "user_id": user_id}, f)

    return auth_url


def handle_callback(state: str, code: str) -> dict:
    """
    Handle the OAuth callback after user consents.
    Loads the code verifier from disk and exchanges the code for tokens.
    Returns user info dict.
    """
    # Load persisted code verifier
    verifier_file = TOKEN_DIR / f"verifier_{state}.json"
    if not verifier_file.exists():
        raise ValueError("Invalid or expired OAuth state. Try signing in again.")

    with open(verifier_file) as f:
        verifier_data = json.load(f)

    user_id = verifier_data.get("user_id", "default")
    code_verifier = verifier_data.get("code_verifier")

    # Clean up verifier file
    verifier_file.unlink(missing_ok=True)

    flow = Flow.from_client_config(
        _client_config(),
        scopes=SCOPES,
        redirect_uri=REDIRECT_URI,
    )
    flow.code_verifier = code_verifier

    flow.fetch_token(code=code)
    credentials = flow.credentials

    # Save tokens
    token_data = {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri,
        "client_id": credentials.client_id,
        "client_secret": credentials.client_secret,
        "scopes": list(credentials.scopes or []),
    }

    with open(_token_path(user_id), "w") as f:
        json.dump(token_data, f)

    # Get channel info
    youtube = build("youtube", "v3", credentials=credentials)
    channel_resp = youtube.channels().list(part="snippet", mine=True).execute()

    channel_name = ""
    channel_id = ""
    if channel_resp.get("items"):
        channel_name = channel_resp["items"][0]["snippet"]["title"]
        channel_id = channel_resp["items"][0]["id"]

    return {
        "user_id": user_id,
        "channel_name": channel_name,
        "channel_id": channel_id,
        "authenticated": True,
    }


def get_credentials(user_id: str = "default") -> Optional[Credentials]:
    """Load stored credentials for a user. Returns None if not authenticated."""
    token_file = _token_path(user_id)
    if not token_file.exists():
        return None

    with open(token_file) as f:
        token_data = json.load(f)

    creds = Credentials(
        token=token_data["token"],
        refresh_token=token_data.get("refresh_token"),
        token_uri=token_data.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=token_data.get("client_id", GOOGLE_CLIENT_ID),
        client_secret=token_data.get("client_secret", GOOGLE_CLIENT_SECRET),
        scopes=token_data.get("scopes", SCOPES),
    )

    return creds


def is_authenticated(user_id: str = "default") -> bool:
    """Check if user has stored credentials."""
    return _token_path(user_id).exists()


# -------------------------------------------------------------------
# YouTube API Operations
# -------------------------------------------------------------------
def get_youtube_service(user_id: str = "default"):
    """Get authenticated YouTube API service."""
    creds = get_credentials(user_id)
    if not creds:
        raise ValueError("Not authenticated. Connect YouTube first.")

    return build("youtube", "v3", credentials=creds)


def push_description(video_id: str, description: str, user_id: str = "default") -> dict:
    """
    Update a YouTube video's description.
    Preserves existing title and other metadata.
    """
    youtube = get_youtube_service(user_id)

    # Get current video data
    video_resp = youtube.videos().list(
        part="snippet",
        id=video_id,
    ).execute()

    if not video_resp.get("items"):
        raise ValueError(f"Video {video_id} not found or not accessible")

    video = video_resp["items"][0]
    snippet = video["snippet"]

    # Update description, keep everything else
    snippet["description"] = description

    # Push update
    update_resp = youtube.videos().update(
        part="snippet",
        body={
            "id": video_id,
            "snippet": {
                "title": snippet["title"],
                "description": description,
                "categoryId": snippet.get("categoryId", "20"),  # 20 = Gaming
                "tags": snippet.get("tags", []),
            },
        },
    ).execute()

    return {
        "video_id": video_id,
        "title": update_resp["snippet"]["title"],
        "updated": True,
    }


def get_video_captions(video_id: str, lang: str = "en", user_id: str = "default") -> list:
    """
    Download captions for a video via YouTube API.
    Falls back to yt-dlp if API captions aren't available.
    """
    youtube = get_youtube_service(user_id)

    captions_resp = youtube.captions().list(
        part="snippet",
        videoId=video_id,
    ).execute()

    # Find matching language caption
    caption_id = None
    for item in captions_resp.get("items", []):
        if item["snippet"]["language"] == lang:
            caption_id = item["id"]
            break

    if not caption_id:
        # No API captions available — fall back to yt-dlp
        return None

    # Download caption content
    caption_content = youtube.captions().download(
        id=caption_id,
        tfmt="vtt",
    ).execute()

    return caption_content


def scan_channel(user_id: str = "default") -> dict:
    """
    Scan a user's YouTube channel for video statistics.
    Returns counts of videos with/without chapters and descriptions.
    """
    youtube = get_youtube_service(user_id)

    # Get channel info
    channel_resp = youtube.channels().list(
        part="snippet,contentDetails,statistics",
        mine=True,
    ).execute()

    if not channel_resp.get("items"):
        raise ValueError("No channel found")

    channel = channel_resp["items"][0]
    uploads_playlist = channel["contentDetails"]["relatedPlaylists"]["uploads"]
    total_videos = int(channel["statistics"].get("videoCount", 0))

    # Sample videos to check description quality
    videos_checked = 0
    no_chapters = 0
    boilerplate_desc = 0

    next_page = None
    while videos_checked < 200:  # Cap at 200 to avoid quota burn
        playlist_resp = youtube.playlistItems().list(
            part="contentDetails",
            playlistId=uploads_playlist,
            maxResults=50,
            pageToken=next_page,
        ).execute()

        video_ids = [item["contentDetails"]["videoId"] for item in playlist_resp.get("items", [])]

        if not video_ids:
            break

        # Get video details
        videos_resp = youtube.videos().list(
            part="snippet",
            id=",".join(video_ids),
        ).execute()

        for video in videos_resp.get("items", []):
            desc = video["snippet"].get("description", "")
            videos_checked += 1

            # Check for chapters (timestamps in description)
            has_chapters = bool(
                __import__("re").search(r"\d{1,2}:\d{2}", desc)
            )
            if not has_chapters:
                no_chapters += 1

            # Check for boilerplate (same description across videos)
            if len(desc) < 50 or desc.count("#") > 10:
                boilerplate_desc += 1

        next_page = playlist_resp.get("nextPageToken")
        if not next_page:
            break

    return {
        "channel_name": channel["snippet"]["title"],
        "channel_id": channel["id"],
        "total_videos": total_videos,
        "videos_checked": videos_checked,
        "no_chapters": no_chapters,
        "boilerplate_descriptions": boilerplate_desc,
        "no_chapters_pct": round(no_chapters / max(videos_checked, 1) * 100),
        "boilerplate_pct": round(boilerplate_desc / max(videos_checked, 1) * 100),
    }


def extract_video_id(youtube_url: str) -> Optional[str]:
    """Extract video ID from various YouTube URL formats."""
    import re
    patterns = [
        r'(?:v=|/v/|youtu\.be/)([a-zA-Z0-9_-]{11})',
        r'(?:embed/)([a-zA-Z0-9_-]{11})',
        r'^([a-zA-Z0-9_-]{11})$',
    ]
    for pattern in patterns:
        m = re.search(pattern, youtube_url)
        if m:
            return m.group(1)
    return None
