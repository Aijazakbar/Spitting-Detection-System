"""
dashboard.py – Flask web dashboard for the Spitting Detection System.

Reads incidents from ``incidents.jsonl`` (written by face_recognition_detection.py)
and presents a live-updating HTML page with:
  - Summary cards  (total incidents, unique persons, last-incident time)
  - Per-person statistics table  (count, first seen, last seen, avg angle)
  - Full incident history table  (most-recent first)

Run
---
    python dashboard.py

Then open http://localhost:5000 in your browser.
The page auto-refreshes every 5 seconds.

Configuration (environment variables)
--------------------------------------
    JSONL_PATH      Path to incidents.jsonl  (default: incidents.jsonl)
    DASHBOARD_HOST  Bind address              (default: 127.0.0.1)
    DASHBOARD_PORT  Port                      (default: 5000)
    DASHBOARD_DEBUG Flask debug mode          (default: 0)
"""

import json
import os
from collections import defaultdict
from datetime import datetime

from flask import Flask, jsonify, render_template_string

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
JSONL_PATH      = os.environ.get("JSONL_PATH",      "incidents.jsonl")
DASHBOARD_HOST  = os.environ.get("DASHBOARD_HOST",  "127.0.0.1")
DASHBOARD_PORT  = int(os.environ.get("DASHBOARD_PORT", "5000"))
DASHBOARD_DEBUG = os.environ.get("DASHBOARD_DEBUG", "0") == "1"

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_incidents():
    """Parse all records from the JSON-lines file. Returns a list of dicts."""
    incidents = []
    if not os.path.exists(JSONL_PATH):
        return incidents
    try:
        with open(JSONL_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        incidents.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except OSError:
        pass
    return incidents


def _build_stats(incidents):
    """Derive summary and per-person stats from a list of incident records."""
    if not incidents:
        return {
            "total": 0,
            "unique_persons": 0,
            "last_incident": "—",
            "persons": [],
        }

    per_person = defaultdict(list)
    for inc in incidents:
        per_person[inc.get("name", "Unknown")].append(inc)

    persons = []
    for name, records in sorted(per_person.items()):
        timestamps = [r["timestamp"] for r in records if "timestamp" in r]
        angles = [r["angle"] for r in records if "angle" in r]
        persons.append({
            "name": name,
            "count": len(records),
            "first_seen": min(timestamps) if timestamps else "—",
            "last_seen":  max(timestamps) if timestamps else "—",
            "avg_angle":  round(sum(angles) / len(angles), 1) if angles else "—",
            "max_angle":  round(max(angles), 1) if angles else "—",
        })

    # Sort persons by incident count descending
    persons.sort(key=lambda p: p["count"], reverse=True)

    all_timestamps = [i["timestamp"] for i in incidents if "timestamp" in i]
    last_incident = max(all_timestamps) if all_timestamps else "—"

    return {
        "total": len(incidents),
        "unique_persons": len(per_person),
        "last_incident": last_incident,
        "persons": persons,
    }


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------
_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Spitting Detection Dashboard</title>
  <!-- Bootstrap 5 (CDN) -->
  <link rel="stylesheet"
        href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
        integrity="sha384-QWTKZyjpPEjISv5WaRU9OFeRpok6YctnYmDr5pNlyT2bRjXh0JMhjY6hW+ALEwIH"
        crossorigin="anonymous">
  <!-- Bootstrap Icons -->
  <link rel="stylesheet"
        href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css">
  <style>
    body { background: #0f1117; color: #e2e8f0; }
    .navbar-brand { font-weight: 700; letter-spacing: .05em; }
    .card { background: #1a1d27; border: 1px solid #2d3148; }
    .card-header { background: #22263a; border-bottom: 1px solid #2d3148; }
    .stat-card .display-5 { font-weight: 700; }
    .table { --bs-table-bg: transparent; --bs-table-color: #e2e8f0;
             --bs-table-border-color: #2d3148; }
    .table thead th { background: #22263a; color: #94a3b8; font-size:.8rem;
                      text-transform:uppercase; letter-spacing:.08em; }
    .table-hover tbody tr:hover { background: rgba(255,255,255,.04); }
    .badge-name { font-size:.85rem; }
    .spinner { width:1rem; height:1rem; }
    #last-updated { font-size:.78rem; color:#64748b; }
    .severity-high   { color:#f87171; font-weight:600; }
    .severity-medium { color:#fbbf24; }
    .severity-low    { color:#34d399; }
  </style>
</head>
<body>

<!-- Navbar -->
<nav class="navbar navbar-dark" style="background:#13162a;">
  <div class="container-fluid">
    <span class="navbar-brand">
      <i class="bi bi-shield-exclamation me-2 text-danger"></i>
      Spitting Detection Dashboard
    </span>
    <span id="last-updated">Auto-refreshes every 5 s</span>
  </div>
</nav>

<div class="container-fluid py-4">

  <!-- Summary cards -->
  <div class="row g-3 mb-4" id="summary-cards">
    <div class="col-sm-4">
      <div class="card stat-card text-center p-3">
        <div class="text-danger mb-1"><i class="bi bi-exclamation-triangle-fill fs-3"></i></div>
        <div class="display-5 text-danger" id="card-total">{{ stats.total }}</div>
        <div class="text-secondary small mt-1">Total Incidents</div>
      </div>
    </div>
    <div class="col-sm-4">
      <div class="card stat-card text-center p-3">
        <div class="text-warning mb-1"><i class="bi bi-people-fill fs-3"></i></div>
        <div class="display-5 text-warning" id="card-persons">{{ stats.unique_persons }}</div>
        <div class="text-secondary small mt-1">Persons Involved</div>
      </div>
    </div>
    <div class="col-sm-4">
      <div class="card stat-card text-center p-3">
        <div class="text-info mb-1"><i class="bi bi-clock-history fs-3"></i></div>
        <div class="h5 text-info mt-2" id="card-last">{{ stats.last_incident }}</div>
        <div class="text-secondary small mt-1">Last Incident</div>
      </div>
    </div>
  </div>

  <div class="row g-3">

    <!-- Per-person summary -->
    <div class="col-lg-5">
      <div class="card h-100">
        <div class="card-header d-flex align-items-center gap-2">
          <i class="bi bi-person-badge text-warning"></i>
          <span class="fw-semibold">Persons Summary</span>
        </div>
        <div class="card-body p-0">
          {% if stats.persons %}
          <table class="table table-hover mb-0 table-sm">
            <thead>
              <tr>
                <th>Name</th>
                <th class="text-center">Incidents</th>
                <th class="text-center">Avg Angle</th>
                <th>Last Seen</th>
              </tr>
            </thead>
            <tbody id="persons-tbody">
              {% for p in stats.persons %}
              <tr>
                <td>
                  {% if p.name == "Unknown" %}
                    <span class="badge bg-secondary badge-name">Unknown</span>
                  {% else %}
                    <span class="badge bg-danger badge-name">{{ p.name }}</span>
                  {% endif %}
                </td>
                <td class="text-center fw-bold
                  {% if p.count >= 5 %}severity-high
                  {% elif p.count >= 2 %}severity-medium
                  {% else %}severity-low{% endif %}">
                  {{ p.count }}
                </td>
                <td class="text-center text-secondary">{{ p.avg_angle }}°</td>
                <td class="text-secondary small">{{ p.last_seen }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
          {% else %}
          <div class="p-4 text-center text-secondary">
            <i class="bi bi-inbox fs-2 d-block mb-2"></i>
            No incidents recorded yet.
          </div>
          {% endif %}
        </div>
      </div>
    </div>

    <!-- Incident history -->
    <div class="col-lg-7">
      <div class="card h-100">
        <div class="card-header d-flex align-items-center gap-2">
          <i class="bi bi-list-ul text-info"></i>
          <span class="fw-semibold">Incident History</span>
          <span class="ms-auto badge bg-danger">{{ stats.total }}</span>
        </div>
        <div class="card-body p-0" style="max-height:520px; overflow-y:auto;">
          {% if incidents %}
          <table class="table table-hover mb-0 table-sm">
            <thead style="position:sticky;top:0;z-index:1;">
              <tr>
                <th>Timestamp</th>
                <th>Name</th>
                <th class="text-center">Frame</th>
                <th class="text-center">Person ID</th>
                <th class="text-center">Angle</th>
              </tr>
            </thead>
            <tbody id="incidents-tbody">
              {% for inc in incidents %}
              <tr>
                <td class="text-secondary small">{{ inc.timestamp }}</td>
                <td>
                  {% if inc.name == "Unknown" %}
                    <span class="badge bg-secondary">Unknown</span>
                  {% else %}
                    <span class="badge bg-danger">{{ inc.name }}</span>
                  {% endif %}
                </td>
                <td class="text-center text-secondary small">{{ inc.frame }}</td>
                <td class="text-center text-secondary small">{{ inc.person_id }}</td>
                <td class="text-center
                  {% if inc.angle >= 40 %}severity-high
                  {% elif inc.angle >= 30 %}severity-medium
                  {% else %}severity-low{% endif %}">
                  {{ inc.angle }}°
                </td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
          {% else %}
          <div class="p-4 text-center text-secondary">
            <i class="bi bi-inbox fs-2 d-block mb-2"></i>
            No incidents recorded yet.
          </div>
          {% endif %}
        </div>
      </div>
    </div>

  </div><!-- /row -->
</div><!-- /container -->

<script>
  // Live-refresh stats and tables every 5 seconds via /api/data
  async function refresh() {
    try {
      const resp = await fetch('/api/data');
      if (!resp.ok) return;
      const data = await resp.json();

      document.getElementById('card-total').textContent   = data.stats.total;
      document.getElementById('card-persons').textContent = data.stats.unique_persons;
      document.getElementById('card-last').textContent    = data.stats.last_incident;

      // Rebuild persons table
      const ptbody = document.getElementById('persons-tbody');
      if (ptbody) {
        ptbody.innerHTML = data.stats.persons.map(p => {
          const badge = p.name === 'Unknown'
            ? `<span class="badge bg-secondary badge-name">Unknown</span>`
            : `<span class="badge bg-danger badge-name">${p.name}</span>`;
          const cls = p.count >= 5 ? 'severity-high' : p.count >= 2 ? 'severity-medium' : 'severity-low';
          return `<tr>
            <td>${badge}</td>
            <td class="text-center fw-bold ${cls}">${p.count}</td>
            <td class="text-center text-secondary">${p.avg_angle}°</td>
            <td class="text-secondary small">${p.last_seen}</td>
          </tr>`;
        }).join('');
      }

      // Rebuild incidents table
      const itbody = document.getElementById('incidents-tbody');
      if (itbody) {
        itbody.innerHTML = data.incidents.map(inc => {
          const badge = inc.name === 'Unknown'
            ? `<span class="badge bg-secondary">Unknown</span>`
            : `<span class="badge bg-danger">${inc.name}</span>`;
          const cls = inc.angle >= 40 ? 'severity-high' : inc.angle >= 30 ? 'severity-medium' : 'severity-low';
          return `<tr>
            <td class="text-secondary small">${inc.timestamp}</td>
            <td>${badge}</td>
            <td class="text-center text-secondary small">${inc.frame}</td>
            <td class="text-center text-secondary small">${inc.person_id}</td>
            <td class="text-center ${cls}">${inc.angle}°</td>
          </tr>`;
        }).join('');
      }

      document.getElementById('last-updated').textContent =
        'Last updated: ' + new Date().toLocaleTimeString();
    } catch (e) { /* silently ignore network errors */ }
  }

  setInterval(refresh, 5000);
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    incidents = list(reversed(_load_incidents()))   # most-recent first
    stats = _build_stats(incidents)
    return render_template_string(_HTML, stats=stats, incidents=incidents)


@app.route("/api/data")
def api_data():
    """JSON endpoint consumed by the browser for live updates."""
    incidents = list(reversed(_load_incidents()))
    stats = _build_stats(incidents)
    return jsonify({"stats": stats, "incidents": incidents})


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Dashboard running at  http://{DASHBOARD_HOST}:{DASHBOARD_PORT}")
    print(f"Reading incidents from {JSONL_PATH!r}")
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=DASHBOARD_DEBUG)
