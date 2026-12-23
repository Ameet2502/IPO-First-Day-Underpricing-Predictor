# Deploy and run it: step by step

## 1. The public page (free, no server)

1. On GitHub open your repository, then **Settings**, then **Pages**. Under
   **Source** choose **GitHub Actions**.
2. Push or upload the files to `main`.
3. Open the **Actions** tab. The run called **page** turns green in about five
   minutes. Your page is at
   `https://ameet2502.github.io/IPO-First-Day-Underpricing-Predictor/`.

A red run means a test failed. The old page stays up. Click the run to see which
test.

## 2. Teach it a new IPO (two minutes)

1. After the first day of trading, note the final price range, the offer price
   and the first-day close from **two** sources.
2. **Actions** tab, **add a deal**, **Run workflow**. Fill in the boxes and press
   the green button.

It refuses if the two closes differ by more than 1%, if the ticker is already
there, or if a date is in the future. Otherwise it refits, tests itself, saves
the deal and rebuilds the page.

Example, from data already in the model: Doncasters, `DPC`, range 28 to 32, offer
33. (It will say "already recorded", which is right.)

## 3. The API (optional)

The page does not need it. Use it when another program wants forecasts.

On your own computer:

```
pip install -r service/requirements.txt
python -m service.newkey
```

That prints a key and its hash. Then, on Windows:

```
set IPO_API_KEYS=<the hash>
python -m uvicorn service.app:app --port 8000
```

Open `http://localhost:8000/docs` to try it. Send the key in a header called
`X-API-Key`.

To host it: sign in at render.com, **New**, **Blueprint**, pick the repository
(it reads `render.yaml`), and paste the hash when asked. The free plan sleeps
when idle, so the first request after a break is slow.

| Address | Does |
| --- | --- |
| `POST /v1/forecast` | the forecast, range and pricing ladder |
| `GET /v1/model` | version, fingerprint, scores, health, limits |
| `GET /readyz`, `/healthz` | for the host's checks |
| `GET /v1/counts` | responses by status since start |

## 4. AI note writer (optional)

Needs a free Groq key (console.groq.com) and a free Vercel account.

1. In Vercel, import the repository. In **Settings**, **Environment Variables**,
   add `GROQ_API_KEY` and `ALLOWED_ORIGIN` = `https://ameet2502.github.io`.
2. Put the address Vercel gives you, plus `/api/memo`, into `web/config.js`.

Never paste the key into a file, a chat or an issue.

## 5. When something goes wrong

| You see | Do this |
| --- | --- |
| An issue titled "Model health: stand_down" | Stop using it. Read the reasons in the issue. Check the last few deals for typing mistakes first |
| "Model health: watch" | Usually no new deals for 60 days. Add some |
| A bad deal was added | Delete its row in `data/fresh/ipos_2026_jun_nov.csv` on GitHub and commit. The page rebuilds |
| A release made the page worse | **Actions**, **page**, open the last good run, **Re-run all jobs** |
| API says "does not match its fingerprint" | Someone edited `artifacts/v3.json`. Run `python -m src.production export-web` |
| A key leaked | Make a new one, replace the hash on the server, restart |
