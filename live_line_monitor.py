"""
Live Line Monitor - Real-time tracking of betting lines
World-class models monitor markets throughout the day
"""

import json
import os
from datetime import datetime
from typing import Any

# Load today's picks
OUTPUT_DIR = "output"
TRACKING_DIR = "tracking"

def load_todays_picks() -> list[dict[str, Any]]:
    """Load the official picks generated at 10 AM"""
    today = datetime.now().strftime("%Y-%m-%d")
    card_file = f"{OUTPUT_DIR}/daily-card-{today}.json"
    
    if not os.path.exists(card_file):
        print(f"No card found for {today}")
        return []
    
    with open(card_file, 'r') as f:
        data = json.load(f)
        return data.get("picks", [])

def calculate_implied_probability(odds: int) -> float:
    """Convert American odds to implied probability"""
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def calculate_ev(true_prob: float, odds: int) -> float:
    """Calculate expected value"""
    implied = calculate_implied_probability(odds)
    if odds > 0:
        profit_mult = odds / 100
    else:
        profit_mult = 100 / abs(odds)
    
    return (true_prob * profit_mult) - (1 - true_prob)

def get_current_market_lines() -> dict[str, Any]:
    """
    Fetch current lines from free sources
    In production, this would call ESPN API or similar
    """
    # Simulated for now - would integrate with real API
    return {
        "Seattle Kraken at Colorado Avalanche": {
            "spread": -1.5,
            "spread_odds": +120,  # Line moved from +130
            "ml": -180
        },
        "St. Louis Blues at Utah Mammoth": {
            "ml": +105  # Moved from +110
        },
        "Los Angeles Kings at Calgary Flames": {
            "total": 6.5,
            "under_odds": -130  # Moved from -125
        }
    }

def check_line_movements(picks: list[dict], current_lines: dict) -> list[dict]:
    """Check how lines have moved and impact on EV"""
    alerts = []
    
    for pick in picks:
        event = pick.get("event", "")
        original_odds = pick.get("odds", 0)
        true_prob = pick.get("true_probability", 0)
        original_ev = pick.get("ev_pct", 0)
        
        # Check if we can find this event in current lines
        current_line = None
        for key in current_lines:
            if key in event or event in key:
                current_line = current_lines[key]
                break
        
        if not current_line:
            continue
        
        # Determine what type of bet and get current odds
        bet_type = pick.get("bet_type", "")
        current_odds = original_odds
        
        if "-1.5" in pick.get("line", "") or "+1.5" in pick.get("line", ""):
            current_odds = current_line.get("spread_odds", original_odds)
        elif "moneyline" in bet_type.lower() or "ml" in bet_type.lower():
            current_odds = current_line.get("ml", original_odds)
        elif "under" in pick.get("line", "").lower():
            current_odds = current_line.get("under_odds", original_odds)
        elif "over" in pick.get("line", "").lower():
            current_odds = current_line.get("over_odds", original_odds)
        
        # Calculate current EV
        current_ev = calculate_ev(true_prob, current_odds)
        ev_change = current_ev - (original_ev / 100)
        
        # Determine status
        status = "unchanged"
        if current_odds != original_odds:
            if current_ev < 0:
                status = "danger"  # No longer +EV
            elif current_ev < 0.05:
                status = "warning"  # Marginal edge
            else:
                status = "moved"  # Line moved but still +EV
        
        alert = {
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "pick": pick.get("pick", ""),
            "original_odds": original_odds,
            "current_odds": current_odds,
            "original_ev_pct": original_ev,
            "current_ev_pct": round(current_ev * 100, 2),
            "ev_change_pct": round(ev_change * 100, 2),
            "status": status,
            "recommendation": get_recommendation(status, current_ev)
        }
        
        alerts.append(alert)
        
        # Print to console for logs
        if status in ["danger", "warning"]:
            print(f"⚠️  ALERT: {event}")
            print(f"   Original: {original_odds} (+{original_ev:.1f}% EV)")
            print(f"   Current: {current_odds} (+{current_ev*100:.1f}% EV)")
            print(f"   Action: {alert['recommendation']}")
            print()
    
    return alerts

def get_recommendation(status: str, current_ev: float) -> str:
    """Get action recommendation based on status"""
    if status == "danger":
        return "PASS - No longer +EV. Do not bet."
    elif status == "warning":
        return "CAUTION - Edge is thin. Only bet if you can get better odds."
    elif status == "moved":
        if current_ev > 0.10:
            return "STRONG - Line moved against public, bigger edge now."
        else:
            return "OK - Still +EV, proceed with original stake."
    else:
        return "UNCHANGED - No line movement."

def save_line_movements(alerts: list[dict]):
    """Save line movement data"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    data = {
        "last_updated": datetime.now().isoformat(),
        "alerts": alerts,
        "summary": {
            "total_picks": len(alerts),
            "danger": len([a for a in alerts if a["status"] == "danger"]),
            "warning": len([a for a in alerts if a["status"] == "warning"]),
            "moved": len([a for a in alerts if a["status"] == "moved"]),
            "unchanged": len([a for a in alerts if a["status"] == "unchanged"])
        }
    }
    
    with open(f"{OUTPUT_DIR}/line-movements.json", 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\n📊 Line Movement Summary:")
    print(f"   Total picks: {data['summary']['total_picks']}")
    print(f"   Danger (avoid): {data['summary']['danger']}")
    print(f"   Warning (caution): {data['summary']['warning']}")
    print(f"   Moved (still good): {data['summary']['moved']}")
    print(f"   Unchanged: {data['summary']['unchanged']}")

def append_to_alert_history(alerts: list[dict]):
    """Append alerts to tracking file"""
    os.makedirs(TRACKING_DIR, exist_ok=True)
    
    import csv
    file_path = f"{TRACKING_DIR}/live-alerts.csv"
    
    file_exists = os.path.exists(file_path)
    
    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['timestamp', 'event', 'pick', 'original_odds', 
                           'current_odds', 'original_ev_pct', 'current_ev_pct',
                           'ev_change_pct', 'status', 'recommendation'])
        
        for alert in alerts:
            writer.writerow([
                alert['timestamp'],
                alert['event'],
                alert['pick'],
                alert['original_odds'],
                alert['current_odds'],
                alert['original_ev_pct'],
                alert['current_ev_pct'],
                alert['ev_change_pct'],
                alert['status'],
                alert['recommendation']
            ])

def main():
    print("🔴 LIVE LINE MONITOR - World-Class Market Tracking")
    print(f"⏰ Check time: {datetime.now().strftime('%Y-%m-%d %I:%M %p ET')}")
    print("="*60)
    
    # Load today's official picks
    picks = load_todays_picks()
    if not picks:
        print("No picks to monitor yet.")
        return
    
    print(f"📋 Monitoring {len(picks)} official picks\n")
    
    # Get current market lines
    current_lines = get_current_market_lines()
    
    # Check movements
    alerts = check_line_movements(picks, current_lines)
    
    # Save results
    save_line_movements(alerts)
    append_to_alert_history(alerts)
    
    print("\n✅ Live monitoring complete")
    print(f"📁 Data saved to: {OUTPUT_DIR}/line-movements.json")

if __name__ == "__main__":
    main()
