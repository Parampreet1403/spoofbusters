# Devpost submission draft (copy-paste)

## Project name
SpoofBusters: catching fake orders no rulebook can see

## Elevator pitch (under 200 characters)
Who you gonna call? Spoofers hide behind fake orders that appear and vanish together. SpoofBusters spots them, explains why in plain English, and tells compliance their real risk of missing abuse.

## Track
Simudyne special track: "Catch the bad trades"

---

## About the project

### Inspiration
Banks and exchanges must catch market abuse like spoofing: fake orders placed to push the price, then cancelled once a real trade fills on the other side. Today's surveillance runs on fixed rules, so compliance teams drown in false alarms and abuse that doesn't fit a rule slips through. Real data is confidential and unlabelled, so nobody can measure how good their surveillance really is. Simudyne's simulator changes that: every spoof comes with an answer key.

### What it does
- **Scores every order** in a trading day for how likely it is to be a spoof (80 labelled training days, 6.2 million orders, 1 in 1,000 is a spoof).
- **Rebuilds the hidden trader.** The data has no trader ID, so we find orders that are *born together and die together*: same side, placed and cancelled within milliseconds, never traded. 73% of spoofs have such a sibling vs 12% of honest orders.
- **Analyst dashboard**: a short ranked alert queue; each alert names the pattern (layering, single large spoof, fleeting), gives one plain-English reason, and shows the order book and the fake orders on a chart. Details open only when clicked.
- **Risk in compliance language.** A Monte Carlo bootstrap (10,000 resamples of unseen days) turns model scores into: "If your team reviews 100 alerts a day, you catch about 76% of spoofing episodes (90% range 70–82%), and 53% of alerts are real."
- **Early warning.** Half a second after a spoof is placed, a placement-time model already puts 61% of spoofing episodes in the day's top 100 alerts, about 2.5 s before spoofs are typically cancelled.
- **AI red team.** Claude played the spoofer and attacked our detector. Staggering layers 1.5 s apart cut accuracy from 0.64 to 0.32; all tricks combined cut it to 0.25. Retraining on those tricks recovered the combined attack to 0.46 (72% of episodes still caught).

### How we built it
- Python, Polars, NumPy, **Microsoft Research's LightGBM**, FastAPI, inline SVG.
- ~70 per-order features from the full message flow: distance from the best price, size vs the day's median and the book, lifetime, cancel without fill, re-pricing, opposite-side trades while resting, and sibling ("co-life") clusters.
- Cross-validation split by trading day; a separate test leaving out one whole stock at a time.
- Claude Code agents ran research, data review, the dashboard, the early-warning model and the red team in parallel; a Claude Fable reviewer found the sibling signal in the data.

### Results (all measured)
| Test | Score (average precision per day; random ≈ 0.001) |
|---|---|
| Simudyne private (secret) test, 25 unseen days | **0.62** (final, one submission) |
| Simudyne public leaderboard | 0.457 → **0.604** after the sibling features (organiser baseline 0.791) |
| Unseen days, seen stocks (cross-validation) | 0.605 |
| Stock never seen in training (average of 5) | 0.50 (Lloyds weakest at 0.27) |
| Unseen day in the dashboard | 25 of the top 30 orders were real spoofs |

### Challenges
- No trader IDs, 1-in-1,000 base rate, and decoys designed to look like spoofs.
- Lloyds (very low share price, huge share counts) generalises worst.
- Wifi drops mid-build; long training runs on a laptop CPU.

### What we learned
- The strongest signal isn't one order; it's the group: spoof layers live and die together.
- Spoofers can spread their orders out, but spreading out weakens the spoof itself, because the fake pressure must be there at the same moment as the real trade.
- Compliance teams need a risk number ("chance of missing N spoofs a day"), not a model score.

### What's next
- **Surveillance crash tests with Simudyne's simulator:** simulate every spoof variant (and the market's reaction to it) to grade any bank's surveillance and retrain against new tricks; our red team only edited orders, the simulator could replay the market properly.
- **News and social sentiment as context:** every simulated day is calibrated to a real stock-day, so news and social posts can be joined by symbol and time. On real data this cuts false alarms (big cancels during breaking news are usually genuine) and catches social-media ramping. It cannot lift this leaderboard because the spoofs were injected independently of news.
- **Follow the money across products:** spoofing rarely lives in one book. Fake orders can sit in the shares while the profit is taken in a linked future or option. Next step: Simudyne simulates the cash and futures books together, with one agent trading both, and SpoofBusters links the fake orders to the profit leg.
- **Same stock on other venues:** layer on the LSE, trade on Cboe or Turquoise. This also removes a big false-alarm class: cancels that follow a price change on another venue are arbitrage, not deception.
- **Event calendar and auction phases:** results releases, ex-dividend dates, index rebalances and auctions explain many honest mass cancels, and flag a separate abuse (marking the close). Free data, easy to join by stock and time.
- **Real enforcement cases as patterns:** encode FCA, SEC and CFTC cases (Coscia, Sarao, JPMorgan) as templates, so an alert can say "matches the Coscia 2011 pattern".
- **Market-maker register and trader IDs:** registered market makers cancel and re-quote all the time; exempting them cuts false alarms. Trader and account IDs on real data link orders across accounts.

## Built with
python, polars, numpy, lightgbm, scikit-learn, fastapi, claude-code, claude

## Links
- Slide deck: https://claude.ai/artifact/U3uh7A29hRqFS1yVqrHLop
- Code: (add GitHub link if pushed)
