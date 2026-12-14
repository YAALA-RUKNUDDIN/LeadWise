# LeadWise

A coaching admissions team has 20 call slots. Which enquiries should staff review first?

LeadWise ranks open enquiries by their estimated chance of joining within 30 days. Select
a row to see the three strongest model signals and a suggested next action. Try a new
enquiry without storing it on the server. **All data is synthetic.**

| Held-out result | LeadWise | Comparison |
|---|---:|---:|
| Eventual joiners among first 20 | 18 | 5 oldest-first |
| Accuracy on 300 enquiries | 78.0% | 60.3% constant prediction |
| Precision / recall / F1 | 70.2% / 77.3% / 73.6% | 0% / 0% / 0% at the same cutoff |

These figures describe one simulation. They do not establish that calling causes enrolment.
[Read the evaluation](reports/Evaluation.md) · [Inspect 20 cases](reports/cases.csv) ·
[See how data was made](data/README.md)

## Run locally

From the repository root in Windows PowerShell, with Python 3.12 installed, run the following.
Activation is optional because the commands call the virtual environment directly.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m leadwise.build
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn leadwise.api:app --host 127.0.0.1 --port 8765
~~~

Open [the call queue](http://127.0.0.1:8765/) or [interactive API docs](http://127.0.0.1:8765/docs).
Use Ctrl+C to stop the server. For subsequent launches only the last command is necessary.
If the port is occupied, use another free port and adjust the URL. On macOS/Linux use
`python3.12 -m venv .venv` and `.venv/bin/python` for the other commands.

No credentials are required. The initial package installation and the Swagger UI assets
for /docs need internet access. The dashboard, training and predictions run locally.
The build regenerates the CSV, split manifest, trusted local model and reports. Timing varies.
Restart the server after rebuilding. Model binaries are excluded from Git. Never load a joblib
file from an untrusted source.

## Try a two-minute review

1. Open **Call queue**. The top row, LW-0628, scores 95. Inspect its first reply, source
   and follow-ups. Search for LW-0096 to see a high-scoring case that turned out wrong.
2. Choose **New enquiry**. Leave the form at its default JEE referral. A first reply
   of 5 minutes conflicts with an age of 0. Clear the reply time and submit again.
   The score should be 64. The session-only row is selected at its global rank.
3. Filter by priority or city. Ranks stay global. Refresh to discard added enquiries.
4. Choose **Model review** for the 20-call comparison, classification mistakes and local timing.
   This page always uses the original held-out snapshot. The working queue never shows outcomes.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | /health | Check model readiness |
| GET | /queue | Sorted synthetic test enquiries without labels, plus form options |
| POST | /predict | Score one validated snapshot without storing it |
| GET | /evaluation | Read aggregate report data |
| GET | /docs | Explore the OpenAPI contract |

In a second PowerShell terminal, run this request against the local server.

~~~powershell
$body = @{
    course = "JEE"
    source = "Referral"
    location = "Hyderabad"
    age_minutes = 0
    response_time_minutes = $null
    follow_ups = 0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/predict -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
~~~

Measured example response (last digits of the probability may vary by platform).

~~~json
{
  "lead_score": 64,
  "priority": "Medium",
  "suggested_action": "Send fee details",
  "reasons": [
    {"feature": "source", "observed": "Referral source", "direction": "Higher"},
    {"feature": "response_time_minutes", "observed": "No reply yet", "direction": "Lower"},
    {"feature": "follow_ups", "observed": "0 follow-ups", "direction": "Lower"}
  ],
  "probability": 0.6357229149505166
}
~~~

Omitting response_time_minutes is equivalent to sending null. Both mean unanswered.
Unknown fields (including joined), unsupported categories, invalid types and impossible
timelines return HTTP 422. Missing or unreadable local models return HTTP 503. Rebuild
and restart if the service is unavailable. Inference failures return HTTP 500 without
a substitute prediction.

## Model design

The training pipeline uses one-hot encoding for course and source, scaled numeric features
and regularized logistic regression. The classifier is fast and its log-odds decompose
exactly into contributions. A constant training-prevalence classifier provides a baseline.
There is no LLM, external model service or generated explanation text.

- Fit on 1,400 rows. Select the binary classification cutoff of 0.44 by validation F1 on
  300 separate rows. Evaluate on the remaining 300. Only the training set determines learned
  preprocessing and the explanation reference.
- Log-transform reply minutes to reduce skew. Use 85 minutes as a fixed placeholder with
  a separate unanswered indicator. Split follow-ups into the first two and later contacts
  to allow diminishing returns. Exclude ID, target and location. City remains a filter.
- For each transformed input, compute `weight × (value − training mean)`. Add contributions
  for columns from the same original field. Rank the five groups by absolute effect,
  breaking ties in the fixed order in scoring.py. Show the first three and their directions.
  Effects within ±0.000001 log-odds are neutral. The training reference plus **all five**
  contributions recovers the model's decision value. Apply the sigmoid to get probability.
  These associations describe the model, with no causal interpretation.
- Rank by full probability, breaking ties by ascending ID. Display the probability times 100
  rounded to the nearest integer. Action rules are illustrative business assumptions.

| Display score | Priority | Recommendation |
|---|---|---|
| 70–100 | High | Call today |
| 40–69 | Medium | Send fee details |
| 0–39 | Low | Follow up in 3 days |

## Project map

| File | Responsibility |
|---|---|
| [schema.py](leadwise/schema.py) | Allowed values, timelines and output schema |
| [generate.py](leadwise/generate.py) | Seeded data and validation |
| [train.py](leadwise/train.py) | Splits, preprocessing, classifier, validation and persistence |
| [scoring.py](leadwise/scoring.py) | Shared features, effects, ranking and actions |
| [api.py](leadwise/api.py) and [static](leadwise/static/) | FastAPI routes and responsive interface |
| [evaluate.py](leadwise/evaluate.py) and [report.py](leadwise/report.py) | Held-out evidence, cost benchmark and report |
| [tests](tests/test_leadwise.py) | Data, leakage, reconstruction, ranking, API and report checks |

For individual stages, use the same environment's Python with `-m leadwise.generate`,
`-m leadwise.train`, then `-m leadwise.evaluate`. The single `-m leadwise.build` command
runs all three in order. Tests expect the build to have completed.

## Scope and limitations

Implemented the synthetic dataset, classifier, three reasons, validated API, evaluation,
cost estimate, ranked dashboard, filtering and temporary scoring. This is a local demo.
There is no authentication, database, CRM integration, outbound messaging, public deployment
or real-world validation. Scores depend on simulator assumptions. Human reviewers should
keep every enquiry in the follow-up process. See the report for real-data safeguards.

## Running safely

Use only synthetic inputs. Keep the demo on loopback. Rebuild the model locally from
the tracked files, and keep the model and reports read-only for the serving process.
For a hosted test, set LEADWISE_MODE to production and LEADWISE_HOSTS to a comma-separated
list of explicit hostnames without ports. This hides the API docs and rejects other hosts.
The app does not load .env automatically. Set variables in the process environment.
Serve behind HTTPS with authentication, rate limits, request timeouts and a 4 KiB body
limit. The scoring route expects fixed-length JSON. Do not put personal data in URLs or logs.
The demo has no user accounts or persistent storage. Do not expose it directly to the internet.
