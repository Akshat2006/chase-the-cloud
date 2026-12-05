# Demo guide (5 minutes)

## Start it
```
ctc demo                   # from any folder (first time: scripts\install_ctc.cmd)
```
A browser tab opens at http://127.0.0.1:7860 (about 20 s to start). The demo runs offline on the laptop and
uses the forecasts already computed on Kaggle (`kaggle_runs/final_run2/case_studies.npz`). It is local only: the
satellite images must not be shared publicly (EUMETSAT licence).

## What to show and say

**Opening line.** "Every 15 minutes a weather satellite photographs the clouds over India in infrared. The colours
are storm clouds: red and white are the tallest. Our AI looks at the last 2 hours and imagines what the next 3 hours
could look like."

**1. Storm replay** (opens on the Wayanad landslide night, forecast made 11:30 pm IST)
- Left: what really happened. Middle: our AI's forecast. Right: the chance of a storm at each place, with the real
  storms outlined in blue.
- Drag **Minutes ahead** from 15 to 180: the red area keeps covering the blue outlines over Kerala.
- Change **Which possible future**: each one is different but realistic. That's the point: weather is uncertain.
- Click **Play the whole 3 hours** for the animation.
- "These dates were kept out of training: the AI never saw this night."

**2. Compare methods** (set Minutes ahead to 120)
- "No-change guess" and "Motion tracking" just copy or shift today's clouds.
- "Standard AI" is close on average but turns the storms into blurry blobs.
- "Our AI" keeps real storm structure.

**3. Why many futures?**
- "Ask a normal AI for one answer and it hedges by blurring. We draw eight sharp futures instead. Where they agree,
  we're confident; where they don't, we say so."

**4. How good is it?**
- Tested on 17 days (2-18 Aug 2025) that no model saw.
- 35 % less error than motion tracking at 1 hour.
- 28 % better than the standard AI once uncertainty counts.
- When it says "90 % sure", it's right 88-92 % of the time.

**5. Try any time** (only if there is time)
- Type a time such as `2024-07-29T20:00` (UTC) and click **Make the forecast**. All four methods run on the laptop
  CPU; our AI takes about 1 minute.

## Likely questions
- *Why not INSAT?* ISRO's MOSDAC data weren't accessible to us; Meteosat-9 covers India every 15 min with an open licence.
- *Does it predict rain?* It predicts cloud-top temperature. Very cold tops (< -38 °C) mark thunderstorms; converting
  to rainfall is future work.
- *Can it predict brand-new storms?* Partly. It catches 2-3 times more new storms than the standard AI, but with
  many false alarms. That's our main limitation.
