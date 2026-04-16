"""
Generate live status page showing current pick viability
Updates throughout the day as lines move
"""

import json
import os
from datetime import datetime

def load_data():
    """Load line movements and today's picks"""
    today = datetime.now().strftime("%Y-%m-%d")
    
    # Load picks
    picks_file = f"output/daily-card-{today}.json"
    picks = []
    if os.path.exists(picks_file):
        with open(picks_file) as f:
            picks = json.load(f).get("picks", [])
    
    # Load line movements
    movements_file = "output/line-movements.json"
    movements = []
    last_updated = "N/A"
    if os.path.exists(movements_file):
        with open(movements_file) as f:
            data = json.load(f)
            movements = data.get("alerts", [])
            last_updated = data.get("last_updated", "N/A")
    
    return picks, movements, last_updated

def get_status_color(status):
    """Get color for status badge"""
    colors = {
        "danger": "#dc2626",    # Red
        "warning": "#f59e0b",   # Orange
        "moved": "#22c55e",     # Green
        "unchanged": "#25523a"  # Dark green
    }
    return colors.get(status, "#667265")

def get_status_emoji(status):
    """Get emoji for status"""
    emojis = {
        "danger": "🚫",
        "warning": "⚠️",
        "moved": "📈",
        "unchanged": "✅"
    }
    return emojis.get(status, "➖")

def generate_live_html(picks, movements, last_updated):
    """Generate live status HTML page"""
    
    # Build pick cards with live status
    pick_cards = []
    for pick in picks:
        event = pick.get("event", "")
        
        # Find matching movement alert
        alert = None
        for m in movements:
            if m["event"] == event:
                alert = m
                break
        
        if not alert:
            # No alert yet, show original data
            alert = {
                "original_odds": pick.get("odds", 0),
                "current_odds": pick.get("odds", 0),
                "original_ev_pct": pick.get("ev_pct", 0),
                "current_ev_pct": pick.get("ev_pct", 0),
                "ev_change_pct": 0,
                "status": "unchanged",
                "recommendation": "Monitoring..."
            }
        
        status_color = get_status_color(alert["status"])
        status_emoji = get_status_emoji(alert["status"])
        
        # Determine odds display
        odds_diff = alert["current_odds"] - alert["original_odds"]
        if odds_diff > 0:
            odds_trend = f"↗️ +{odds_diff}"
            odds_class = "positive"
        elif odds_diff < 0:
            odds_trend = f"↘️ {odds_diff}"
            odds_class = "negative"
        else:
            odds_trend = "➖"
            odds_class = "neutral"
        
        card = f'''
        <article class="pick {alert['status']}">
          <div class="status-bar" style="background: {status_color}"></div>
          <div class="rank">{pick.get('rank', '#')}</div>
          <div class="status-badge" style="background: {status_color}20; color: {status_color}">
            {status_emoji} {alert['status'].upper()}
          </div>
          <p class="sport">{pick.get('sport', 'N/A')}</p>
          <h2 class="event">{event}</h2>
          <p class="bet">{pick.get('pick', 'N/A')}</p>
          
          <div class="grid">
            <div class="mini">
              <span>Original Odds</span>
              <strong>{alert['original_odds']:+,d}</strong>
            </div>
            <div class="mini">
              <span>Current Odds</span>
              <strong class="{odds_class}">{alert['current_odds']:+,d} {odds_trend}</strong>
            </div>
            <div class="mini">
              <span>Original EV</span>
              <strong>{alert['original_ev_pct']:+.1f}%</strong>
            </div>
            <div class="mini">
              <span>Current EV</span>
              <strong class="{'positive' if alert['current_ev_pct'] > 0 else 'negative'}">
                {alert['current_ev_pct']:+.1f}%
              </strong>
            </div>
            <div class="mini">
              <span>EV Change</span>
              <strong class="{'positive' if alert['ev_change_pct'] >= 0 else 'negative'}">
                {alert['ev_change_pct']:+.1f}%
              </strong>
            </div>
            <div class="mini">
              <span>Original Stake</span>
              <strong>${pick.get('stake', 0):.2f}</strong>
            </div>
          </div>
          
          <div class="recommendation {alert['status']}">
            <strong>RECOMMENDATION:</strong> {alert['recommendation']}
          </div>
          
          <p class="reason">{pick.get('reasoning', '')}</p>
        </article>
        '''
        pick_cards.append(card)
    
    # Count by status
    danger_count = len([m for m in movements if m.get("status") == "danger"])
    warning_count = len([m for m in movements if m.get("status") == "warning"])
    good_count = len([m for m in movements if m.get("status") in ["moved", "unchanged"]])
    
    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Live Pick Status - {datetime.now().strftime('%Y-%m-%d')}</title>
  <meta http-equiv="refresh" content="300"> <!-- Auto-refresh every 5 minutes -->
  <style>
    :root {{
      --bg: #f4ecdd;
      --paper: #fffaf1;
      --ink: #192218;
      --muted: #667265;
      --green: #25523a;
      --gold: #b6822f;
      --red: #dc2626;
      --orange: #f59e0b;
      --line: rgba(25, 34, 24, 0.12);
      --shadow: 0 14px 28px rgba(60, 44, 15, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: 'Segoe UI', Arial, sans-serif;
      background: linear-gradient(180deg, #f8f2e7, var(--bg));
      color: var(--ink);
    }}
    main {{
      width: min(100%, 560px);
      margin: 0 auto;
      padding: 14px 12px 30px;
    }}
    .hero {{
      background: rgba(255, 250, 241, 0.96);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      padding: 18px 16px;
      margin-bottom: 14px;
    }}
    .eyebrow {{
      margin: 0 0 8px;
      text-transform: uppercase;
      letter-spacing: 0.16em;
      font-size: 11px;
      font-weight: 700;
      color: var(--green);
    }}
    h1 {{
      margin: 0;
      font-size: 32px;
      line-height: 0.92;
    }}
    .live-indicator {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #dc262620;
      color: #dc2626;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      margin-top: 10px;
    }}
    .live-indicator::before {{
      content: '';
      width: 8px;
      height: 8px;
      background: #dc2626;
      border-radius: 50%;
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.5; }}
    }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin-top: 14px;
    }}
    .summary-item {{
      background: rgba(37, 82, 58, 0.06);
      padding: 12px;
      border-radius: 16px;
      text-align: center;
    }}
    .summary-item.danger {{ background: #dc262620; }}
    .summary-item.warning {{ background: #f59e0b20; }}
    .summary-item.good {{ background: #22c55e20; }}
    .summary-item span {{
      display: block;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .summary-item strong {{
      display: block;
      font-size: 24px;
      font-weight: 700;
    }}
    .section-title {{
      margin: 18px 4px 10px;
      font-size: 17px;
      font-weight: 700;
    }}
    .pick {{
      background: rgba(255, 250, 241, 0.96);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      padding: 16px 14px;
      margin-bottom: 12px;
      position: relative;
      overflow: hidden;
    }}
    .pick.danger {{ border-color: #dc2626; }}
    .pick.warning {{ border-color: #f59e0b; }}
    .status-bar {{
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 4px;
    }}
    .rank {{
      display: inline-block;
      min-width: 32px;
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(182,130,47,0.18);
      color: var(--green);
      font-weight: 700;
      font-size: 12px;
      text-align: center;
    }}
    .status-badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      margin-left: 8px;
      vertical-align: middle;
    }}
    .sport {{
      margin: 12px 0 4px;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--green);
      font-weight: 700;
    }}
    .event {{
      margin: 0;
      font-size: 20px;
      line-height: 1.1;
    }}
    .bet {{
      margin: 10px 0 12px;
      font-size: 17px;
      font-weight: 700;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      margin: 12px 0;
    }}
    .mini {{
      padding: 10px 12px;
      border-radius: 12px;
      background: rgba(37, 82, 58, 0.06);
    }}
    .mini span {{
      display: block;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
    }}
    .mini strong {{
      display: block;
      margin-top: 4px;
      font-size: 16px;
    }}
    .mini strong.positive {{ color: #22c55e; }}
    .mini strong.negative {{ color: #dc2626; }}
    .mini strong.neutral {{ color: var(--muted); }}
    .recommendation {{
      margin: 12px 0;
      padding: 10px 14px;
      border-radius: 12px;
      font-size: 13px;
      line-height: 1.5;
    }}
    .recommendation.danger {{
      background: #dc262620;
      color: #dc2626;
      border: 1px solid #dc2626;
    }}
    .recommendation.warning {{
      background: #f59e0b20;
      color: #b45309;
      border: 1px solid #f59e0b;
    }}
    .recommendation.moved,
    .recommendation.unchanged {{
      background: #22c55e20;
      color: var(--green);
      border: 1px solid #22c55e;
    }}
    .reason {{
      margin: 12px 0 0;
      color: var(--muted);
      line-height: 1.55;
      font-size: 13px;
    }}
    .foot {{
      margin-top: 16px;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.6;
      text-align: center;
    }}
    .refresh-note {{
      background: rgba(182,130,47,0.15);
      border-radius: 12px;
      padding: 12px;
      margin: 10px 0;
      font-size: 12px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <p class="eyebrow">Live Market Monitor</p>
      <h1>Pick Status Dashboard</h1>
      <div class="live-indicator">● LIVE UPDATES EVERY 2 HOURS</div>
      
      <div class="summary-grid">
        <div class="summary-item danger">
          <span>AVOID</span>
          <strong>{danger_count}</strong>
        </div>
        <div class="summary-item warning">
          <span>CAUTION</span>
          <strong>{warning_count}</strong>
        </div>
        <div class="summary-item good">
          <span>GOOD TO GO</span>
          <strong>{good_count}</strong>
        </div>
      </div>
      
      <div class="refresh-note">
        📱 This page auto-refreshes every 5 minutes.<br>
        Last updated: {last_updated}
      </div>
    </section>

    <div class="section-title">Today's Picks - Live Status</div>
    
    {''.join(pick_cards)}
    
    <p class="foot">
      Live monitoring runs at 12pm, 2pm, 4pm, 6pm, 8pm, 10pm ET<br>
      Check back before placing bets to ensure picks are still +EV
    </p>
  </main>
</body>
</html>
'''
    
    return html

def main():
    print("📊 Generating live status page...")
    
    picks, movements, last_updated = load_data()
    
    if not picks:
        print("⚠️ No picks found for today")
        return
    
    html = generate_live_html(picks, movements, last_updated)
    
    os.makedirs("output", exist_ok=True)
    with open("output/live-status.html", "w") as f:
        f.write(html)
    
    print(f"✅ Live status page created: output/live-status.html")
    print(f"   Picks: {len(picks)}")
    print(f"   Last updated: {last_updated}")

if __name__ == "__main__":
    main()
