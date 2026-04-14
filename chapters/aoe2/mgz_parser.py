"""
AoE2 Replay Parser — wraps mgz-fast to extract structured game data.

Produces normalized game data dict used by strategy_detector.py
"""
import os
from collections import defaultdict
from mgz.fast import operation, meta
from mgz.fast.header import parse
from mgz.fast.enums import Operation, Action

from .strategy_detector import CIV_NAMES, TECH_IDS, UNIT_IDS, BUILDING_IDS


def parse_replay(filepath, game_duration=None):
    """
    Parse an AoE2 DE replay file using mgz-fast.
    
    Args:
        filepath: path to .aoe2record file
        game_duration: known game duration in seconds (for proportional timing).
                       If None, uses sequence numbers as raw time.
    
    Returns:
        dict with normalized game data ready for strategy_detector
    """
    with open(filepath, "rb") as f:
        eof = os.fstat(f.fileno()).st_size
        header = parse(f)
        meta(f)
        
        # Extract player info
        players = []
        de_players = header.get("de", {}).get("players", [])
        header_players = header.get("players", [])
        
        for i, p in enumerate(header_players):
            name = p.get("name", b"").decode("utf-8", errors="replace").strip()
            civ_id = p.get("civilization_id", 0)
            civ_name = CIV_NAMES.get(civ_id, f"civ_{civ_id}")
            
            team = 0
            if i < len(de_players):
                team = de_players[i].get("team_id", 0)
            
            players.append({
                "index": i,
                "name": name,
                "civ_id": civ_id,
                "civ_name": civ_name,
                "team": team,
            })
        
        # Parse all actions
        raw_actions = []
        max_seq = 0
        
        while f.tell() < eof:
            try:
                op_type, payload = operation(f)
            except EOFError:
                break
            
            if op_type == Operation.ACTION:
                action_type, action_data = payload
                if action_data:
                    seq = action_data.get("sequence", 0)
                    if seq > max_seq:
                        max_seq = seq
                    raw_actions.append((action_type, action_data))
    
    # Convert sequence numbers to game time
    def seq_to_time(seq):
        if game_duration and max_seq > 0:
            return seq / max_seq * game_duration
        return seq / 1000.0  # fallback: assume ~1000 seq per second
    
    # Extract structured events
    researches = []
    tributes = []
    unit_queues = []
    builds = []
    deletes = []
    resigns = []
    
    for action_type, adata in raw_actions:
        if not adata:
            continue
        
        t = seq_to_time(adata.get("sequence", 0))
        pid = adata.get("player_id", 0)
        
        if action_type == Action.RESEARCH:
            researches.append({
                "time": t,
                "player_id": pid,
                "technology_id": adata.get("technology_id"),
                "technology_name": TECH_IDS.get(adata.get("technology_id"), 
                                                 f"tech_{adata.get('technology_id')}"),
            })
        
        elif action_type == Action.DE_TRIBUTE:
            target_raw = adata.get("target_player_id", b"\x00")
            target = target_raw[0] if isinstance(target_raw, bytes) else target_raw
            
            food = adata.get("food", 0)
            wood = adata.get("wood", 0) 
            stone = adata.get("stone", 0)
            gold = adata.get("gold", 0)
            
            if food + wood + stone + gold > 0:
                tributes.append({
                    "time": t,
                    "player_id": pid,
                    "target": target,
                    "food": food,
                    "wood": wood,
                    "stone": stone,
                    "gold": gold,
                })
        
        elif action_type == Action.DE_QUEUE:
            unit_queues.append({
                "time": t,
                "player_id": pid,
                "unit_id": adata.get("unit_id"),
                "unit_name": UNIT_IDS.get(adata.get("unit_id"),
                                           f"unit_{adata.get('unit_id')}"),
                "amount": adata.get("amount", 1),
            })
        
        elif action_type == Action.BUILD:
            builds.append({
                "time": t,
                "player_id": pid,
                "building_id": adata.get("building_id"),
                "building_name": BUILDING_IDS.get(adata.get("building_id"),
                                                   f"building_{adata.get('building_id')}"),
                "x": adata.get("x"),
                "y": adata.get("y"),
            })
        
        elif action_type == Action.DELETE:
            deletes.append({
                "time": t,
                "player_id": pid,
                "object_ids": adata.get("object_ids", []),
            })
        
        elif action_type == Action.RESIGN:
            resigns.append({
                "time": t,
                "player_id": pid,
            })
    
    # Compute per-player summaries
    player_summaries = {}
    for p in players:
        pid = p["index"]
        p_builds = [b for b in builds if b["player_id"] == pid]
        p_units = [u for u in unit_queues if u["player_id"] == pid]
        p_tributes_sent = [t for t in tributes if t["player_id"] == pid]
        p_tributes_recv = [t for t in tributes if t["target"] == pid]
        
        total_sent = sum(t["food"] + t["wood"] + t["stone"] + t["gold"] 
                        for t in p_tributes_sent)
        total_recv = sum(t["food"] + t["wood"] + t["stone"] + t["gold"]
                        for t in p_tributes_recv)
        
        unit_counts = defaultdict(int)
        for u in p_units:
            unit_counts[u["unit_name"]] += u["amount"]
        
        player_summaries[pid] = {
            "buildings_placed": len(p_builds),
            "units_trained": sum(u["amount"] for u in p_units),
            "top_units": dict(sorted(unit_counts.items(), key=lambda x: -x[1])[:5]),
            "resources_tributed": total_sent,
            "resources_received": total_recv,
            "is_slinger": total_sent > 1000 and len(p_builds) < 20,
        }
    
    return {
        "filepath": filepath,
        "players": players,
        "player_summaries": player_summaries,
        "researches": researches,
        "tributes": tributes,
        "unit_queues": unit_queues,
        "builds": builds,
        "deletes": deletes,
        "resigns": resigns,
        "game_duration": game_duration,
        "max_sequence": max_seq,
    }
