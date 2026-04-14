"""
AoE2 Strategy Detector — matches replay data against known strategy patterns.

Uses mgz-fast parsed data + strategy JSON library to identify what strategies
are being played and flag chapter-worthy moments.
"""
import json
import os
from pathlib import Path
from collections import defaultdict

# AoE2 civilization ID → name mapping (DE)
CIV_NAMES = {
    1: "Britons", 2: "Franks", 3: "Goths", 4: "Teutons", 5: "Japanese",
    6: "Chinese", 7: "Byzantines", 8: "Persians", 9: "Saracens", 10: "Turks",
    11: "Vikings", 12: "Mongols", 13: "Celts", 14: "Spanish", 15: "Aztecs",
    16: "Mayans", 17: "Huns", 18: "Koreans", 19: "Italians", 20: "Indians",
    21: "Incas", 22: "Magyars", 23: "Slavs", 24: "Portuguese", 25: "Ethiopians",
    26: "Malians", 27: "Berbers", 28: "Khmer", 29: "Malay", 30: "Burmese",
    31: "Vietnamese", 32: "Bulgarians", 33: "Cumans", 34: "Lithuanians",
    35: "Tatars", 36: "Burgundians", 37: "Sicilians", 38: "Poles",
    39: "Bohemians", 40: "Dravidians", 41: "Bengalis", 42: "Gurjaras",
    43: "Romans", 44: "Armenians", 45: "Georgians",
}

# Key tech IDs (from game data files, used in RESEARCH actions)
TECH_IDS = {
    22: "Loom", 101: "Feudal Age", 102: "Castle Age", 103: "Imperial Age",
    8: "Town Watch", 14: "Horse Collar", 55: "Gold Mining", 67: "Forging",
    68: "Iron Casting", 74: "Long Swordsman", 75: "Blast Furnace",
    76: "Chain Mail Armor", 77: "Plate Mail Armor", 80: "Fletching",
    82: "Bodkin Arrow", 83: "Bracer", 194: "Bow Saw", 202: "Wheelbarrow",
    203: "Hand Cart", 213: "Arbalester", 215: "Cavalier", 
    249: "Hand Cart", 257: "Onager", 278: "Stone Shaft Mining",
    322: "Siege Engineers", 602: "Architecture",
    875: "Light Cavalry",
}

# Key unit IDs (from game data files, used in DE_QUEUE actions)
UNIT_IDS = {
    4: "Archer", 5: "Hand Cannoneer", 6: "Elite Skirmisher", 7: "Skirmisher",
    13: "Fishing Ship", 17: "Trade Cog", 21: "War Galley", 24: "Cavalry Archer",
    35: "Battering Ram", 36: "Bombard Cannon", 38: "Knight", 39: "Cavalier",
    41: "Huskarl", 46: "Janissary", 73: "Militia", 74: "Man-at-Arms",
    75: "Long Swordsman", 76: "Two-Handed Swordsman", 77: "Champion",
    83: "Villager", 93: "Spearman", 125: "Monk", 128: "Trade Cart",
    232: "Woad Raider", 239: "War Elephant", 250: "Longboat",
    279: "Scorpion", 280: "Mangonel", 283: "Siege Onager",
    329: "Camel Rider", 331: "Trebuchet",
    358: "Pikeman", 359: "Halberdier",
    420: "Cavalier", 441: "Paladin", 448: "Scout Cavalry",
    546: "Light Cavalry", 569: "Hussar",
    692: "Berserk", 694: "Elite Berserk",
    725: "Jaguar Warrior",
    751: "Eagle Scout", 752: "Eagle Warrior", 753: "Elite Eagle Warrior",
    771: "Condottiero", 882: "Condottiero",
    1258: "Condottiero (DE)",
}

BUILDING_IDS = {
    12: "Barracks", 45: "Dock", 49: "Siege Workshop", 50: "Farm",
    68: "Mill", 70: "House", 79: "Watch Tower", 82: "Castle",
    84: "Market", 87: "Archery Range", 101: "Stable",
    104: "University", 109: "Town Center", 199: "Fish Trap",
    209: "Lumber Camp", 234: "Mining Camp", 235: "Guard Tower",
    236: "Bombard Tower", 276: "Wonder",
    487: "Stone Gate", 490: "Palisade Gate",
    562: "Palisade Wall", 598: "Outpost",
}


def load_strategies(strategy_dir=None):
    """Load all strategy definitions from JSON files."""
    if strategy_dir is None:
        strategy_dir = Path(__file__).parent / "strategies"
    
    strategies = {}
    for f in Path(strategy_dir).glob("*.json"):
        with open(f) as fh:
            data = json.load(fh)
            strategies[data["short_name"]] = data
    return strategies


def detect_strategies(game_data):
    """
    Analyze parsed game data and detect which strategies are being used.
    
    Args:
        game_data: dict with keys:
            - players: list of {name, civ_id, civ_name, team}
            - researches: list of {time, player_id, technology_id}
            - tributes: list of {time, player_id, target, food, wood, stone, gold}
            - unit_queues: list of {time, player_id, unit_id, amount}
            - builds: list of {time, player_id, building_id, x, y}
            - deletes: list of {time, player_id, object_ids}
    
    Returns:
        list of detected strategies with confidence and chapter moments
    """
    strategies = load_strategies()
    detections = []
    
    for strat_name, strat in strategies.items():
        result = _check_strategy(strat, game_data)
        if result["confidence"] > 0.3:
            detections.append(result)
    
    return sorted(detections, key=lambda x: -x["confidence"])


def _check_strategy(strat, game_data):
    """Check if a specific strategy matches the game data."""
    result = {
        "strategy": strat["name"],
        "short_name": strat["short_name"],
        "confidence": 0.0,
        "signals": [],
        "chapters": [],
        "players": {},
    }
    
    players = game_data.get("players", [])
    tributes = game_data.get("tributes", [])
    unit_queues = game_data.get("unit_queues", [])
    researches = game_data.get("researches", [])
    builds = game_data.get("builds", [])
    
    # Check civ combo
    detection = strat.get("detection", {})
    civ_combo = detection.get("civ_combo", {})
    if civ_combo:
        required = set(c.upper() for c in civ_combo.get("same_team", []))
        # Group players by team
        teams = defaultdict(list)
        for p in players:
            teams[p.get("team", 0)].append(p)
        
        for team_id, team_players in teams.items():
            team_civs = set(p.get("civ_name", "").upper() for p in team_players)
            if required.issubset(team_civs):
                result["confidence"] += civ_combo.get("confidence", 0.3)
                result["signals"].append(f"Civ combo found: {required}")
                # Identify roles
                for p in team_players:
                    civ = p.get("civ_name", "").upper()
                    req_civs = strat.get("required_civs", {})
                    for role, civs in (req_civs or {}).items():
                        if civ in [c.upper() for c in civs]:
                            result["players"][role] = p
    
    # Check sling pattern (tribute detection)
    sling = detection.get("sling_pattern", {})
    if sling and tributes:
        # Find players who tribute heavily to one target
        tribute_totals = defaultdict(lambda: defaultdict(float))
        for t in tributes:
            sender = t.get("player_id")
            target = t.get("target")
            total = t.get("food", 0) + t.get("wood", 0) + t.get("stone", 0) + t.get("gold", 0)
            tribute_totals[sender][target] += total
        
        min_count = sling.get("tribute_count_min", 5)
        tribute_counts = defaultdict(int)
        for t in tributes:
            sender = t.get("player_id")
            total = t.get("food", 0) + t.get("gold", 0)
            if total > 0:
                tribute_counts[sender] += 1
        
        for sender, count in tribute_counts.items():
            if count >= min_count:
                result["confidence"] += sling.get("confidence", 0.5)
                result["signals"].append(
                    f"Player {sender} tributed {count} times (sling detected)"
                )
                # Find first tribute for chapter
                for t in tributes:
                    if t["player_id"] == sender:
                        total = t.get("food", 0) + t.get("gold", 0)
                        if total > 0:
                            result["chapters"].append({
                                "time": t["time"],
                                "label": f"Sling Begins — P{sender} feeding ally",
                                "type": "sling_start",
                            })
                            break
                break
    
    # Check unit spam
    unit_spam = detection.get("unit_spam", {})
    if unit_spam:
        target_uid = unit_spam.get("unit_id")
        alt_uid = detection.get("alt_unit_id")
        min_count = unit_spam.get("min_count", 10)
        
        player_unit_counts = defaultdict(int)
        for q in unit_queues:
            uid = q.get("unit_id")
            if uid == target_uid or uid == alt_uid:
                player_unit_counts[q["player_id"]] += q.get("amount", 1)
        
        for pid, count in player_unit_counts.items():
            if count >= min_count:
                result["confidence"] += unit_spam.get("confidence", 0.5)
                unit_name = unit_spam.get("unit_name", str(target_uid))
                result["signals"].append(
                    f"P{pid} produced {count} {unit_name}"
                )
                # Find first production for chapter
                for q in unit_queues:
                    if q["player_id"] == pid and q["unit_id"] in (target_uid, alt_uid):
                        result["chapters"].append({
                            "time": q["time"],
                            "label": f"First {unit_name} Produced",
                            "type": "unit_spam_start",
                        })
                        break
    
    # Check forward buildings (castle drop, tower rush)
    fwd = detection.get("forward_castle", {}) or detection.get("forward_tower", {})
    if fwd:
        target_bid = fwd.get("building_id")
        for b in builds:
            if b.get("building_id") == target_bid:
                result["chapters"].append({
                    "time": b["time"],
                    "label": f"P{b['player_id']} places {BUILDING_IDS.get(target_bid, 'building')} at ({b.get('x','?')},{b.get('y','?')})",
                    "type": "forward_building",
                })
    
    # Cap confidence at 1.0
    result["confidence"] = min(result["confidence"], 1.0)
    
    # Add age-up chapters from researches
    age_techs = {101: "Feudal Age", 102: "Castle Age", 103: "Imperial Age"}
    for r in researches:
        tid = r.get("technology_id")
        if tid in age_techs:
            result["chapters"].append({
                "time": r["time"],
                "label": f"P{r['player_id']} reaches {age_techs[tid]}",
                "type": "age_up",
            })
    
    # Sort chapters by time
    result["chapters"].sort(key=lambda x: x.get("time", 0))
    
    return result


def format_chapters(detections, game_duration=None):
    """Format detected strategies into YouTube chapter text."""
    all_chapters = []
    
    for det in detections:
        if det["confidence"] > 0.3:
            for ch in det["chapters"]:
                all_chapters.append(ch)
    
    # Deduplicate and sort
    seen = set()
    unique = []
    for ch in sorted(all_chapters, key=lambda x: x.get("time", 0)):
        key = (int(ch.get("time", 0)) // 10, ch["label"])
        if key not in seen:
            seen.add(key)
            unique.append(ch)
    
    lines = []
    for ch in unique:
        t = ch.get("time", 0)
        mins = int(t // 60)
        secs = int(t % 60)
        lines.append(f"{mins}:{secs:02d} {ch['label']}")
    
    return "\n".join(lines)
