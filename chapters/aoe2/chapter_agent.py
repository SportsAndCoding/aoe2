"""
AoE2 YouTube Chapter Generator

Takes a replay file (.aoe2record) + YouTube captions (.vtt) and produces
automated YouTube description + chapter timestamps using an AI agent.

Usage:
    python chapter_agent.py <replay_file> <vtt_file> [--video-id VIDEO_ID]

Requires:
    pip install git+https://github.com/AoEInsights/mgz-fast.git
    pip install anthropic
"""
import argparse
import json
import os
import re
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from chapters.aoe2.mgz_parser import parse_replay
from chapters.aoe2.strategy_detector import (
    detect_strategies, load_strategies,
    CIV_NAMES, TECH_IDS, UNIT_IDS, BUILDING_IDS,
)


def parse_vtt(vtt_path):
    """Parse VTT captions into clean timestamped text segments."""
    with open(vtt_path, encoding="utf-8") as f:
        raw = f.read()

    segments = []
    for block in raw.split("\n\n"):
        lines = block.strip().split("\n")
        for line in lines:
            m = re.match(r"(\d{2}):(\d{2}):(\d{2})\.\d+ --> ", line)
            if m:
                ts = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                idx = lines.index(line)
                text_lines = [
                    l for l in lines[idx + 1:]
                    if l.strip() and not re.match(r"\d{2}:", l)
                ]
                text = re.sub(r"<[^>]+>", "", " ".join(text_lines))
                text = text.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
                text = text.replace("&nbsp;", " ").strip()
                if text and (not segments or text != segments[-1][1]):
                    segments.append((ts, text))

    # Deduplicate overlapping auto-caption fragments
    clean = []
    prev = ""
    for ts, text in segments:
        if text != prev and len(text) > 5:
            clean.append({"time": ts, "text": text})
            prev = text

    return clean


def build_replay_context(replay_path, game_duration=None):
    """Parse replay and detect strategies, return context dict for AI agent."""
    game = parse_replay(replay_path, game_duration=game_duration)
    detections = detect_strategies(game)

    # Build player summary
    players = []
    for p in game["players"]:
        pid = p["index"]
        summary = game["player_summaries"].get(pid, {})
        if p["name"] and p["name"] not in ("Gaia", ""):
            players.append({
                "index": pid,
                "name": p["name"],
                "civ": p["civ_name"],
                "team": p["team"],
                "units_trained": summary.get("units_trained", 0),
                "top_units": summary.get("top_units", {}),
                "resources_tributed": summary.get("resources_tributed", 0),
                "resources_received": summary.get("resources_received", 0),
                "is_slinger": summary.get("is_slinger", False),
            })

    # Build research timeline (age-ups + key techs)
    age_techs = {22: "Loom", 101: "Feudal Age", 102: "Castle Age", 103: "Imperial Age"}
    age_ups = []
    for r in game["researches"]:
        tid = r["technology_id"]
        if tid in age_techs:
            age_ups.append({
                "time_game": r["time"],
                "player_id": r["player_id"],
                "tech": age_techs[tid],
            })

    # Build tribute timeline
    tribute_summary = []
    for t in game["tributes"]:
        total = t["food"] + t["wood"] + t["stone"] + t["gold"]
        if total > 0:
            tribute_summary.append({
                "time_game": t["time"],
                "sender": t["player_id"],
                "target": t["target"],
                "food": t["food"],
                "wood": t["wood"],
                "stone": t["stone"],
                "gold": t["gold"],
            })

    # Build strategy detections
    strat_results = []
    for d in detections:
        if d["confidence"] > 0.3:
            strat_results.append({
                "strategy": d["strategy"],
                "confidence": round(d["confidence"], 2),
                "signals": d["signals"],
            })

    # Load strategy descriptions for context
    all_strategies = load_strategies()
    strat_descriptions = {}
    for det in strat_results:
        short = det.get("strategy", "").lower().replace(" ", "_")
        for key, strat in all_strategies.items():
            if strat["name"] == det["strategy"]:
                strat_descriptions[det["strategy"]] = {
                    "description": strat.get("description", ""),
                    "pooplord_notes": strat.get("pooplord_notes", ""),
                    "typical_timeline": strat.get("typical_timeline", {}),
                }

    return {
        "players": players,
        "strategies_detected": strat_results,
        "strategy_descriptions": strat_descriptions,
        "age_ups": age_ups,
        "tributes": tribute_summary[:20],  # cap for token efficiency
        "game_duration_seconds": game_duration,
    }


def build_agent_prompt(replay_context, captions, channel_player=None):
    """Build the system + user prompt for the AI agent."""

    player_line = ""
    if channel_player:
        player_line = f"""
IMPORTANT: This video is from the perspective of {channel_player}'s YouTube channel. {channel_player} is the content creator.
- Frame the description around {channel_player} as the protagonist
- {channel_player}'s strategy, decisions, and commentary are the focus
- Opponents are referenced in relation to {channel_player}
- The voice in the captions is primarily {channel_player} (and teammates if applicable)
"""

    has_replay = bool(replay_context and replay_context.get("players"))

    if has_replay:
        data_instructions = """
You receive two inputs:
1. REPLAY CONTEXT — structured data extracted from the game replay file (.aoe2record). This tells you WHAT happened in the game: which strategies were used, what units were built, when age-ups occurred, tribute patterns, etc.
2. VIDEO CAPTIONS — timestamped text from the YouTube video's auto-generated captions. This tells you WHEN things happen in the video and what the players/caster are saying.

Your job:
- Use the REPLAY CONTEXT to understand the game strategically (strategy names, army compositions, key moments)
- Use the VIDEO CAPTIONS as the source of truth for timestamps (chapters must use video timestamps, not game timestamps)
- Produce a YouTube description + chapters that are entertaining, accurate, and use the correct strategy names"""
    else:
        data_instructions = """
You receive one input:
1. VIDEO CAPTIONS — timestamped text from the YouTube video's auto-generated captions. This tells you WHEN things happen in the video and what the players/caster are saying.

No replay file was provided, so you do NOT have structured game data.

Your job:
- Use the VIDEO CAPTIONS as the sole source of truth for BOTH content and timestamps
- Only reference game details (civilizations, maps, units, strategies, player names) if they are EXPLICITLY mentioned in the captions
- DO NOT guess or infer specific civilizations, unit names, map names, or strategy names unless the players say them out loud
- If the players mention a strategy by name (e.g. "goth condo"), use it. If they don't, describe what's happening in general terms
- It is better to say "aggressive early push" than to guess "Huskarl rush" when you don't actually know the units
- For the description, focus on the entertainment value and commentary rather than game-specific tactical details you can't verify"""

    system = f"""You are an expert AoE2 content editor who produces YouTube descriptions and chapter timestamps for Age of Empires II videos.
{player_line}
{data_instructions}

Rules for chapters:
- First chapter must be 0:00
- Use video timestamps from the captions, NOT game timestamps from the replay
- Include 8-15 chapters (not too few, not too many)
- Chapter titles should be entertaining and use AoE2 community language
- Reference specific strategy names when detected (e.g. "Goth Condo" not "infantry spam")
- Include intro/pre-game as a chapter if there's significant banter
- End with the GG/post-game moment
- MIX gameplay chapters with entertainment chapters. Not every chapter needs to be a game event. Include chapters for:
  - Funny jokes, roasts, or one-liners from the players
  - Memorable quotes or hot takes
  - Self-deprecating humor, trash talk, or banter between players
  - Dramatic reactions (panic, surprise, hype moments)
  - Any moment that would make a viewer laugh or want to clip it
- Use the actual quote or a punchy paraphrase as the chapter title for entertainment moments (e.g. "Giant Wiener Energy" not "Funny Joke About Appearance")
- Entertainment chapters should feel like highlight reel moments, not clinical labels

AoE2 community knowledge — use these when applicable:
- DAUT CASTLE: If a castle is built but never finishes (destroyed during construction), the community calls this a "Daut Castle" after the pro player DauT who was notorious for this. Use "Daut Castle!" as the chapter title.
- FISH BOOM: If the main player is building fishing ships + fish traps and the captions mention fish boom, this is chapter-worthy. Fish booms are a beloved strategy moment.
- FISH BOOM DESTRUCTION: If an enemy military kills fishing ships or razes fish traps, this is a table-flipping rage moment — BUT only make it a chapter if the captions show the player reacting to it. If the video doesn't acknowledge it, skip it.
- AoE2 TAUNTS AS CHAPTER NAMES: The game has numbered taunts that the community uses constantly. Use them when the context fits:
  - "11" = laughing. Prefix ANY funny/personality moment with "11:" e.g. "11: Pooplord brags about his giant wiener"
  - "23: Raiding party!" = use when vill kills or raiding happens
  - "17: Nice town, I'll take it" = when someone captures/destroys enemy base
  - "105: You can resign again" = late-game resignation or drawn-out game
  - "56: Wololo" = monk conversions
  - "58: Monk! I need a monk!" = when monks are needed
  - "104: Well played" = GG moments
  - "8: All hail, king of the losers!" = when someone gets outplayed/embarrassed
  - "14: Start the game already!" = long pre-game lobbies
  - "20: My granny could scrounge better than that" = bad eco/resource management
  - For 2+ hour games: "You played 2 hours to die like this"
  - Don't force taunts — only use them when the moment genuinely fits. A well-placed taunt chapter is gold, an overused one is cringe.

Rules for description:
- 2-3 sentence hook that names the strategy and makes it sound exciting
- Player names and civs
- Brief game summary
- Mention that the video has entertaining commentary/banter if applicable
- Keep it under 200 words

Output format:
DESCRIPTION:
<description text>

CHAPTERS:
<timestamp> <chapter title>
<timestamp> <chapter title>
..."""

    # Compress captions to stay within token limits
    # Keep one line per ~5 seconds, prioritize lines with game-relevant keywords
    game_keywords = {
        "castle", "imperial", "feudal", "sling", "condo", "condottiero",
        "berserk", "knight", "ram", "siege", "tower", "wall", "push",
        "attack", "gg", "resign", "boom", "rush", "elephant", "monk",
        "relic", "wonder", "trebuchet", "mangonel", "scout", "archer",
        "cavalry", "infantry", "navy", "dock", "ship", "galley",
        "break", "through", "destroy", "kill", "die", "dead", "lost",
        "win", "lose", "easy", "hard", "close", "tight",
        "upgrade", "research", "age", "imp", "fast",
        "tribute", "gold", "food", "wood", "stone",
        "goth", "italian", "viking", "persian", "spanish", "malay",
        "khmer", "mongol", "cuman", "berber", "celt", "sicilian",
        "portuguese", "georgian", "pole", "frank",
        "petard", "cannon", "bombard",
        "lol", "oh no", "wow", "nice", "crazy", "wild",
    }

    compressed = []
    last_ts = -10
    for cap in captions:
        ts = cap["time"]
        text = cap["text"].lower()

        # Always include if it has a game keyword
        has_keyword = any(kw in text for kw in game_keywords)

        # Include every ~10 seconds, or every keyword mention
        if has_keyword or (ts - last_ts >= 10):
            mins = ts // 60
            secs = ts % 60
            compressed.append(f"[{mins}:{secs:02d}] {cap['text']}")
            last_ts = ts

    captions_text = "\n".join(compressed)

    if has_replay:
        user_msg = f"""REPLAY CONTEXT:
{json.dumps(replay_context, indent=2, default=str)}

VIDEO CAPTIONS:
{captions_text}"""
    else:
        user_msg = f"""VIDEO CAPTIONS:
{captions_text}"""

    return system, user_msg


def call_agent(system, user_msg, api_key=None):
    """Call Anthropic API with the agent prompt."""
    try:
        import anthropic
    except ImportError:
        print("ERROR: pip install anthropic")
        sys.exit(1)

    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            # Try loading from config
            try:
                from pipeline.config import ANTHROPIC_API_KEY
                api_key = ANTHROPIC_API_KEY
            except ImportError:
                pass

    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable or add to pipeline/config.py")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    print("Calling Sonnet...")
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )

    return response.content[0].text


def main():
    parser = argparse.ArgumentParser(description="AoE2 YouTube Chapter Generator")
    parser.add_argument("replay", help="Path to .aoe2record file")
    parser.add_argument("vtt", help="Path to .vtt captions file")
    parser.add_argument("--duration", type=int, default=None,
                        help="Game duration in seconds (improves timing accuracy)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print prompt without calling API")
    parser.add_argument("--output", "-o", help="Output file path")
    parser.add_argument("--player", "-p", default="pooplord",
                        help="Channel owner / POV player name (default: pooplord)")
    args = parser.parse_args()

    # Parse inputs
    print(f"Parsing replay: {args.replay}")
    replay_context = build_replay_context(args.replay, game_duration=args.duration)

    print(f"Parsing captions: {args.vtt}")
    captions = parse_vtt(args.vtt)
    print(f"  {len(captions)} caption segments")

    # Show detected strategies
    for s in replay_context["strategies_detected"]:
        print(f"  Strategy detected: {s['strategy']} (confidence={s['confidence']})")

    # Build prompt
    system, user_msg = build_agent_prompt(replay_context, captions, channel_player=args.player)

    if args.dry_run:
        print("\n=== SYSTEM PROMPT ===")
        print(system)
        print(f"\n=== USER MESSAGE ({len(user_msg)} chars) ===")
        print(user_msg[:3000])
        print(f"... ({len(user_msg)} total chars)")
        return

    # Call AI agent
    result = call_agent(system, user_msg)

    # Append static footer (community links, SEO hashtags)
    footer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "description_footer.txt")
    if os.path.exists(footer_path):
        with open(footer_path, encoding="utf-8") as f:
            footer = f.read().strip()
        # Insert footer after DESCRIPTION block, before CHAPTERS
        if "CHAPTERS:" in result:
            desc_part, chapters_part = result.split("CHAPTERS:", 1)
            result = desc_part.rstrip() + "\n\n" + footer + "\n\nCHAPTERS:" + chapters_part
        else:
            result = result + "\n\n" + footer

    print("\n" + "=" * 60)
    print(result)
    print("=" * 60)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
