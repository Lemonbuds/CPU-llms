# log-report

**Task**

This task has nothing to do with the documents.

Write a function summarize(lines) for web server logs. Each line looks like
`2026-03-14T09:26:53Z GET /api/users/42 200 123ms`
(timestamp, method, path, status, duration). Lines that do not match are counted and skipped. Return a dict with: 'requests' (number of valid lines), 'malformed' (number of skipped lines), 'by_status_class' (dict such as {'2xx': 10, '5xx': 1}), 'slowest' (list of the 3 slowest requests as (path, duration_ms) tuples, slowest first, ties in input order), 'p95_ms' (the 95th percentile of the durations by the nearest-rank method, None if there are no valid lines), and 'busiest_hour' (the 'YYYY-MM-DDTHH' with most requests, the earliest one on ties, None if there are none). In paths, a segment made only of digits is replaced by ':id' before anything is reported.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (675 tokens, started after 202.5 s, complete after 367.7 s, ended by itself)

```python
import re
from datetime import datetime

_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) ([A-Z]+) (\S+) (\d{3}) (\d+)ms$"
)


def _normalize_path(path):
    parts = path.split("/")
    return "/".join(":id" if part.isdigit() else part for part in parts)


def summarize(lines):
    requests = 0
    malformed = 0
    by_status_class = {}
    durations = []
    slowest_candidates = []  # (duration, input_index, normalized_path)
    hour_counts = {}

    for index, line in enumerate(lines):
        match = _LINE_RE.match(line)
        if not match:
            malformed += 1
            continue

        timestamp, _method, path, status_str, duration_str = match.groups()

        # Validate timestamp is a real calendar date/time.
        try:
            datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            malformed += 1
            continue

        if not path.startswith("/"):
            malformed += 1
            continue

        status = int(status_str)
        if not 100 <= status <= 599:
            malformed += 1
            continue

        duration = int(duration_str)
        normalized_path = _normalize_path(path)

        requests += 1
        durations.append(duration)
        slowest_candidates.append((duration, index, normalized_path))

        status_class = f"{status // 100}xx"
        by_status_class[status_class] = by_status_class.get(status_class, 0) + 1

        hour = timestamp[:13]  # YYYY-MM-DDTHH
        hour_counts[hour] = hour_counts.get(hour, 0) + 1

    # Slowest first; ties keep input order (stable sort by -duration).
    slowest_candidates.sort(key=lambda item: (-item[0], item[1]))
    slowest = [(path, duration) for duration, _idx, path in slowest_candidates[:3]]

    if durations:
        sorted_durations = sorted(durations)
        rank = (95 * len(sorted_durations) + 99) // 100  # ceil(0.95 * n)
        p95_ms = sorted_durations[rank - 1]
    else:
        p95_ms = None

    if hour_counts:
        # Most requests; earliest hour on ties.
        busiest_hour = min(hour_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    else:
        busiest_hour = None

    return {
        "requests": requests,
        "malformed": malformed,
        "by_status_class": by_status_class,
        "slowest": slowest,
        "p95_ms": p95_ms,
        "busiest_hour": busiest_hour,
    }
```

The function validates each log line, normalizes numeric path segments to `:id`, and computes counts, status classes, slowest requests, the nearest-rank p95, and the busiest hour.

<details><summary>Thinking (429 tokens)</summary>

Write function summarize(lines) for web server logs. Each line looks like `2026-03-14T09:26:53Z GET /api/users/42 200 123ms` (timestamp, method, path, status, duration). Lines that do not match are counted and skipped. Return dict with: 'requests', 'malformed', 'by_status_class', 'slowest' (list of 3 slowest as (path, duration_ms) tuples, slowest first, ties in input order), 'p95_ms' (95th percentile nearest-rank, None if none), 'busiest_hour' ('YYYY-MM-DDTHH' most requests, earliest on ties, None if none). In paths, segment made only of digits replaced by ':id' before anything reported.

Need parse validation. Likely strict regex: timestamp format? Probably validate ISO? Use regex: ^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z \S+ \S+ \d{3} \d+ms$ ? Method uppercase? Path starts / ? Status 100-599? Duration integer? Need reasonable.

Probably tests expect malformed for bad lines. Implement validation: timestamp parse via datetime.strptime? Must be valid date. Method: [A-Z]+ . Path: starts / no spaces. Status: 3 digits 100-599? Duration: digits + ms, maybe allow? Use \d+ms

Normalize path: split '/', replace digit-only segments with ':id'. Keep leading slash.

by_status_class: key f"{status//100}xx"

slowest: sort by -duration stable input order, take 3.

p95: sorted durations ascending, rank = ceil(0.95*n) -1 index.

busiest_hour: extract first 13 chars of timestamp (YYYY-MM-DDTHH). Count, max by count then earliest lexicographically (which chronological). Use sorted.

Return dict.

Provide file with function only? Complete python file.

<|eom|><|start|>assistant to=user

</details>
