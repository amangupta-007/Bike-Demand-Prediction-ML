"""Generate the assignment's 180-row SYNTHETIC bike-demand dataset (seed 42)."""
import csv, math, random
from pathlib import Path

rng = random.Random(42)
rows = []
for day in range(1, 181):
    weekday = day % 7
    temp = 15 + 10 * math.sin(day / 28) + rng.uniform(-2, 2)
    rain = int(rng.random() < 0.25)
    demand = max(0, round(40 + 2 * temp - 18 * rain + 10 * (weekday < 5) + rng.uniform(-8, 8)))
    rows.append([day, weekday, temp, rain, demand])

output = Path(__file__).resolve().parents[1] / "data" / "bike_demand.csv"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["day", "weekday", "temp", "rain", "demand"])
    writer.writerows(rows)
print(f"Generated {len(rows)} SYNTHETIC rows using random.Random(42): {output}")
