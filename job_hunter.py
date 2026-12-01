Here is `job_hunter.py` with expanded, plain-language comments explaining why each block exists, what edge cases it handles, and how data moves from search to email. No behavior or logic was changed.

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
import json
import os
import re
import smtplib
import ssl
from zoneinfo import ZoneInfo

from jobspy import scrape_jobs
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==============================================================================
# 1. CONFIGURATION
# Adjust search terms, pay floor, lookback window, or commute radius here.
# ==============================================================================
SEARCH_TERMS = [
    "HEOR",
    "Real World Evidence",
    "Health Economics",
    "Biostatistician",
    "Outcomes Research",
    "Senior Research Analyst",
    "Data Scientist",
    "Research Scientist",
    "Data Engineer",
]

PRIMARY_LOCATION = "New York, NY"
SEARCH_RADIUS_MILES = 50  # Covers NYC plus Northern/Central NJ train corridors
MIN_SALARY = 105000  # Minimum acceptable annualized salary in USD
HOURS_OLD = 30  # 30-hour window adds a 6-hour buffer in case a daily cron job runs late
RESULTS_PER_TERM = 15  # Max results requested per term per board to keep runtime fast
HIRINGCAFE_WORKERS = 4  # Parallel threads for HiringCafe API calls (keep modest to avoid 429s)
MCP_PROTOCOL_VERSION = "2025-03-26"  # Streamable HTTP MCP protocol version

# Matches explicit "hybrid", "2 days"–"4 days" schedules, or "flexible on-site" phrasing.
# Word boundaries (\b) help avoid false matches like "hybridization".
HYBRID_RE = re.compile(r"\bhybrid\b|\b[2-4] days\b|flexible on-site", re.IGNORECASE)

HIRINGCAFE_MCP_URL = "https://hiringcafe.com/api/mcp"
NY_TZ = ZoneInfo("America/New_York")


# ==============================================================================
# 2. HTTP SESSION & DATA NORMALIZATION HELPERS
# ==============================================================================
def build_http_session() -> requests.Session:
    """Create an HTTP Session with automatic retries and backoff on transient errors."""
    retry = Retry(
        total=3,  # Up to 3 retry attempts per request
        backoff_factor=1.0,  # Waits ~1s, 2s, 4s between retries
        status_forcelist=(429, 500, 502, 503, 504),  # Retry rate limits and server errors
        allowed_methods=frozenset(["POST"]),  # MCP calls use HTTP POST
        raise_on_status=False,  # Let caller inspect resp.status_code explicitly
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def safe_url(raw_url: object) -> str:
    """Return raw_url only if it uses http(s); otherwise return an empty string.

    Prevents malicious or malformed schemes (such as javascript: or data:) from
    appearing in email links or log output.
    """
    if raw_url is None or pd.isna(raw_url):
        return ""
    url = str(raw_url).strip()
    if not url or url.lower() == "nan":
        return ""
    if url.lower().startswith(("http://", "https://")):
        return url
    return ""


def clean_str(val: object, default: str = "") -> str:
    """Convert a value to a clean string, replacing None, NaN, or blank text with default."""
    if val is None or pd.isna(val):
        return default
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def annualize_salary(amount: object, interval: object) -> float | None:
    """Convert non-annual pay rates (hourly, daily, weekly, monthly) to annual estimates.

    Returns None when amount is missing/non-numeric or when interval is unrecognized,
    so rows without clear salary numbers are not falsely treated as below MIN_SALARY.
    """
    val = pd.to_numeric(amount, errors="coerce")
    if pd.isna(val):
        return None
    numeric_val = float(val)

    # Check pd.isna(interval) explicitly so a NaN interval doesn't stay NaN during `or`
    freq = "yearly" if pd.isna(interval) else str(interval).strip().lower()
    if not freq:
        freq = "yearly"

    multipliers = {
        "yearly": 1.0,
        "annual": 1.0,
        "annually": 1.0,
        "monthly": 12.0,
        "weekly": 52.0,
        "daily": 260.0,  # Standard 5-day workweek x 52 weeks
        "hourly": 2080.0,  # Standard 40-hour workweek x 52 weeks
    }
    factor = multipliers.get(freq)
    if factor is None:
        return None
    return numeric_val * factor


# ==============================================================================
# 3. HIRINGCAFE MCP FETCHER
# ==============================================================================
def initialize_mcp_session(
    session: requests.Session, base_headers: dict[str, str]
) -> tuple[dict[str, str], str]:
    """Run the MCP initialize + notifications/initialized sequence.

    Captures Mcp-Session-Id and negotiated protocolVersion if the server returns them.
    """
    headers = dict(base_headers)
    negotiated_version = MCP_PROTOCOL_VERSION
    init_id = "init-1"
    init_payload = {
        "jsonrpc": "2.0",
        "id": init_id,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "job-hunter", "version": "1.0.0"},
        },
    }
    try:
        resp = session.post(
            HIRINGCAFE_MCP_URL, json=init_payload, headers=headers, timeout=15
        )
        # Store session header if provided for subsequent requests
        session_id = resp.headers.get("Mcp-Session-Id") or resp.headers.get(
            "mcp-session-id"
        )
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        if resp.ok and resp.text.strip():
            # Handle both plain JSON and SSE ("data: {...}") lines
            for line in resp.text.splitlines():
                stripped = line.strip()
                raw = (
                    stripped.removeprefix("data:").strip()
                    if stripped.startswith("data:")
                    else stripped
                )
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                items = msg if isinstance(msg, list) else [msg]
                for item in items:
                    if isinstance(item, dict) and item.get("id") == init_id:
                        res = item.get("result")
                        if isinstance(res, dict) and isinstance(
                            res.get("protocolVersion"), str
                        ):
                            negotiated_version = res["protocolVersion"]
                            headers["MCP-Protocol-Version"] = negotiated_version

            # Notify the server that initialization is complete
            notify_payload = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            session.post(
                HIRINGCAFE_MCP_URL, json=notify_payload, headers=headers, timeout=10
            )
    except Exception as exc:
        print(f"[HiringCafe] MCP handshake warning: {exc}")

    return headers, negotiated_version


def parse_mcp_payload(
    raw_json: str, term: str, expected_id: str
) -> list[dict[str, object]]:
    """Extract normalized job records from a JSON-RPC response matching expected_id.

    Raises ValueError on JSON-RPC errors or MCP tool errors so the calling worker
    records the term query as failed rather than treating it as zero jobs.
    """
    parsed = json.loads(raw_json)
    messages = parsed if isinstance(parsed, list) else [parsed]
    rows: list[dict[str, object]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        # Ignore messages meant for other request IDs in shared streams
        if msg.get("id") != expected_id:
            continue
        if msg.get("error"):
            raise ValueError(f"RPC error for '{term}': {str(msg['error'])[:200]}")

        result = msg.get("result")
        if not isinstance(result, dict):
            continue
        if result.get("isError"):
            raise ValueError(
                f"Tool error for '{term}': {str(result.get('content'))[:200]}"
            )

        content = result.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            if not isinstance(item, dict) or item.get("type") != "text":
                continue
            text_val = item.get("text")
            if not isinstance(text_val, str) or not text_val.strip():
                continue

            # Tool text payloads are usually JSON; non-JSON messages (e.g. status notes)
            # are logged and skipped without failing the whole term.
            try:
                payload_data = json.loads(text_val)
            except json.JSONDecodeError:
                print(
                    f"[HiringCafe] Non-JSON text item for '{term}': {text_val[:120]}"
                )
                continue

            jobs = (
                payload_data
                if isinstance(payload_data, list)
                else payload_data.get("jobs", [])
                if isinstance(payload_data, dict)
                else []
            )
            if not isinstance(jobs, list):
                continue

            for job in jobs:
                if not isinstance(job, dict):
                    continue
                rows.append({
                    "Source": "HiringCafe",
                    "Company": clean_str(
                        job.get("company_name") or job.get("company"), "Unknown"
                    ),
                    "Title": clean_str(job.get("title"), "Untitled Role"),
                    "Location": clean_str(job.get("location"), PRIMARY_LOCATION),
                    "Annual_Max_Salary": annualize_salary(
                        job.get("max_salary"),
                        job.get("salary_frequency")
                        or job.get("salary_interval")
                        or job.get("interval"),
                    ),
                    "URL": safe_url(job.get("apply_url") or job.get("url")),
                })

    return rows


def fetch_hiring_cafe_one_term(
    headers: dict[str, str],
    base_payload: dict[str, object],
    term: str,
) -> tuple[list[dict[str, object]], bool]:
    """Fetch HiringCafe results for a single search term in its own HTTP session.

    Returns (rows, failed_flag). Uses a fresh Session per worker thread to avoid
    sharing mutable session state across threads.
    """
    request_id = f"search-{term}"
    payload = copy.deepcopy(base_payload)
    payload["id"] = request_id
    payload["params"]["arguments"]["search"] = term

    try:
        with build_http_session() as worker_session:
            resp = worker_session.post(
                HIRINGCAFE_MCP_URL, json=payload, headers=headers, timeout=20
            )
            if resp.status_code >= 400:
                print(f"[HiringCafe] HTTP {resp.status_code} for '{term}'")
                return [], True

            # Extract JSON payloads from SSE ("data: ...") or standard JSON bodies
            json_chunks: list[str] = []
            for line in resp.text.splitlines():
                stripped = line.strip()
                if stripped.startswith("data:"):
                    json_chunks.append(stripped.removeprefix("data:").strip())
            if not json_chunks and resp.text.strip():
                json_chunks.append(resp.text.strip())

            term_rows: list[dict[str, object]] = []
            for chunk in json_chunks:
                term_rows.extend(parse_mcp_payload(chunk, term, request_id))
            return term_rows, False
    except Exception as exc:
        print(f"[HiringCafe] Query failed for '{term}': {exc}")
        return [], True


def fetch_hiring_cafe_jobs() -> tuple[pd.DataFrame, int]:
    """Run HiringCafe searches across all SEARCH_TERMS using a worker pool.

    Returns (jobs_dataframe, failure_count).
    """
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    with build_http_session() as init_session:
        headers, _ = initialize_mcp_session(init_session, base_headers)

    # HiringCafe filters by whole days; round up so partial days aren't cut short
    days_back = max(1, (HOURS_OLD + 23) // 24)
    base_payload: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": "search-template",
        "method": "tools/call",
        "params": {
            "name": "search_jobs",
            "arguments": {
                "search": "",
                "location": PRIMARY_LOCATION,
                "radius_miles": SEARCH_RADIUS_MILES,
                "workplace_types": ["Hybrid"],
                "employment_types": ["Full Time"],
                "seniority_levels": ["Mid Level", "Senior Level"],
                "min_salary": MIN_SALARY,
                "posted_within_days": days_back,
                "limit": min(25, RESULTS_PER_TERM),
            },
        },
    }

    all_rows: list[dict[str, object]] = []
    failures = 0

    with ThreadPoolExecutor(max_workers=HIRINGCAFE_WORKERS) as pool:
        futures = {
            pool.submit(fetch_hiring_cafe_one_term, headers, base_payload, term): term
            for term in SEARCH_TERMS
        }
        for future in as_completed(futures):
            rows, failed = future.result()
            if failed:
                failures += 1
            all_rows.extend(rows)

    return pd.DataFrame(all_rows), failures


# ==============================================================================
# 4. LINKEDIN FETCHER (SEQUENTIAL TO RESPECT RATE LIMITS)
# ==============================================================================
def fetch_linkedin_jobs() -> tuple[pd.DataFrame, int]:
    """Scrape recent LinkedIn jobs sequentially and filter for hybrid wording.

    Fetches descriptions so "hybrid" or "2-4 days" in the body text can be matched,
    and runs sequentially to reduce rate-limiting / block risk.
    """
    frames: list[pd.DataFrame] = []
    failures = 0

    for term in SEARCH_TERMS:
        try:
            df = scrape_jobs(
                site_name=["linkedin"],
                search_term=term,
                location=PRIMARY_LOCATION,
                distance=SEARCH_RADIUS_MILES,
                results_wanted=RESULTS_PER_TERM,
                hours_old=HOURS_OLD,
                linkedin_fetch_description=True,
                verbose=0,
            )
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as exc:
            failures += 1
            print(f"[LinkedIn] Query failed for '{term}': {exc}")

    if not frames:
        return pd.DataFrame(), failures

    raw = pd.concat(frames, ignore_index=True)

    # Align columns safely even if a board omits an optional field
    needed_cols = [
        "title",
        "company",
        "location",
        "description",
        "max_amount",
        "interval",
        "job_url",
    ]
    aligned = raw.reindex(columns=needed_cols)

    title_str = aligned["title"].fillna("").astype(str)
    loc_str = aligned["location"].fillna("").astype(str)
    desc_str = aligned["description"].fillna("").astype(str)
    combined_text = title_str + " " + loc_str + " " + desc_str

    hybrid_mask = combined_text.str.contains(HYBRID_RE, na=False)
    filtered = aligned[hybrid_mask].copy()

    if filtered.empty:
        return pd.DataFrame(), failures

    annualized = [
        annualize_salary(amt, interval)
        for amt, interval in zip(filtered["max_amount"], filtered["interval"])
    ]

    result_df = pd.DataFrame({
        "Source": "LinkedIn",
        "Company": [clean_str(c, "Unknown") for c in filtered["company"]],
        "Title": [clean_str(t, "Untitled Role") for t in filtered["title"]],
        "Location": [clean_str(loc, PRIMARY_LOCATION) for loc in filtered["location"]],
        "Annual_Max_Salary": annualized,
        "URL": [safe_url(u) for u in filtered["job_url"]],
    })
    return result_df, failures


# ==============================================================================
# 5. CLEANING, DEDUPLICATION & SALARY FILTER
# ==============================================================================
def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize fields, deduplicate postings, and apply the annualized salary floor."""
    if df.empty:
        return df

    work = df.copy()
    work["Source"] = [clean_str(s, "Unknown") for s in work["Source"]]
    work["Company"] = [clean_str(c, "Unknown") for c in work["Company"]]
    work["Title"] = [clean_str(t, "Untitled Role") for t in work["Title"]]
    work["Location"] = [clean_str(l, PRIMARY_LOCATION) for l in work["Location"]]
    work["URL"] = [safe_url(u) for u in work["URL"]]

    work["_norm_url"] = work["URL"].str.lower()
    work["_norm_company"] = work["Company"].str.lower()
    work["_norm_title"] = work["Title"].str.lower()
    work["_norm_loc"] = work["Location"].str.lower()

    # Step 1: Deduplicate rows with a URL by exact URL; deduplicate rows without a URL
    # by company + title + location so distinct roles aren't accidentally merged.
    has_url = work["_norm_url"] != ""
    with_url = work[has_url].drop_duplicates(subset=["_norm_url"])
    without_url = work[~has_url].drop_duplicates(
        subset=["_norm_company", "_norm_title", "_norm_loc"]
    )
    deduped = pd.concat([with_url, without_url], ignore_index=True)

    # Step 2: Collapse duplicate company + title pairs across sources (e.g. HiringCafe + LinkedIn)
    deduped = deduped.drop_duplicates(subset=["_norm_company", "_norm_title"])

    # Step 3: Keep roles with undisclosed pay (NaN) or annualized max >= MIN_SALARY
    salaries = pd.to_numeric(deduped["Annual_Max_Salary"], errors="coerce")
    filtered = deduped[salaries.isna() | (salaries >= MIN_SALARY)]

    return filtered.drop(
        columns=["_norm_url", "_norm_company", "_norm_title", "_norm_loc"]
    ).reset_index(drop=True)


# ==============================================================================
# 6. EMAIL DELIVERY (PLAIN TEXT + ESCAPED HTML + VERIFIED TLS)
# ==============================================================================
def send_email_digest(
    df: pd.DataFrame,
    sender_email: str,
    app_password: str,
    recipient_email: str,
) -> None:
    """Build and send a multipart (plain-text + HTML) digest over SSL SMTP."""
    now_ny = datetime.now(NY_TZ)
    today_str = now_ny.strftime("%b %d")
    days_back = max(1, (HOURS_OLD + 23) // 24)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Hybrid Research & HEOR Digest ({len(df)} Roles) - {today_str}"
    msg["From"] = sender_email
    msg["To"] = recipient_email

    header_line = (
        f"Daily Hybrid Matches - NYC & NJ (${MIN_SALARY:,}+ target) - {today_str}"
    )
    rows_html: list[str] = []
    plain_lines: list[str] = [header_line, ""]

    # Build HTML rows directly with itertuples to avoid pandas column-width truncation
    # and escape all scraped text to prevent HTML/script injection in email clients.
    for r in df.itertuples(index=False):
        source = clean_str(r.Source, "Unknown")
        company = clean_str(r.Company, "Unknown")
        title = clean_str(r.Title, "Untitled Role")
        location = clean_str(r.Location, PRIMARY_LOCATION)
        link = safe_url(r.URL)

        apply_cell = (
            f'<a href="{escape(link, quote=True)}">Open Role</a>' if link else "N/A"
        )
        rows_html.append(
            "<tr>"
            + "".join(
                f"<td>{escape(v)}</td>" for v in (source, company, title, location)
            )
            + f"<td>{apply_cell}</td></tr>"
        )
        plain_lines.append(
            f"- [{source}] {title} at {company} ({location}) -> {link or 'N/A'}"
        )

    html_table = (
        '<table border="1" cellpadding="6">'
        "<tr><th>Source</th><th>Company</th><th>Title</th>"
        "<th>Location</th><th>Apply</th></tr>"
        + "".join(rows_html)
        + "</table>"
    )

    html_body = f"""\
<html>
  <body style="font-family: Arial, sans-serif; color: #222;">
    <h3>Daily Hybrid Matches - NYC &amp; NJ (${MIN_SALARY:,}+ target)</h3>
    <p>Recent roles matched within roughly the past {days_back} day(s) ({HOURS_OLD}h lookback):</p>
    {html_table}
  </body>
</html>
"""

    msg.attach(MIMEText("\n".join(plain_lines), "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # Use explicit default SSL context to verify server TLS certificates
    tls_context = ssl.create_default_context()
    with smtplib.SMTP_SSL(
        "smtp.gmail.com", 465, context=tls_context, timeout=20
    ) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)

    # Avoid logging recipient_email so CI/Action logs stay clean
    print(f"Digest sent with {len(df)} roles.")


# ==============================================================================
# 7. MAIN ENTRY POINT
# ==============================================================================
def main() -> None:
    """Coordinate scraping, filtering, alerting, and exit status reporting."""
    # Read required secrets upfront so missing config fails immediately
    sender_email = os.environ["EMAIL_USER"]
    app_password = os.environ["EMAIL_PASS"]
    recipient_email = os.environ["EMAIL_TO"]

    hc_df, hc_failures = fetch_hiring_cafe_jobs()
    li_df, li_failures = fetch_linkedin_jobs()

    # Mark a source "dead" if every query failed or returned zero raw rows
    hc_dead = hc_failures >= len(SEARCH_TERMS) or hc_df.empty
    li_dead = li_failures >= len(SEARCH_TERMS) or li_df.empty

    # If both sources failed completely, exit non-zero without sending an empty digest
    if hc_dead and li_dead:
        raise SystemExit(1)

    combined = pd.concat([hc_df, li_df], ignore_index=True)
    matches = clean_and_filter(combined)

    if matches.empty:
        print("No matching roles found for this run.")
        if hc_dead or li_dead:
            raise SystemExit(1)
        return

    send_email_digest(matches, sender_email, app_password, recipient_email)

    # If only one source was dead, the healthy source's email still went out;
    # exit non-zero afterward so CI/Actions flags the partial outage.
    if hc_dead or li_dead:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

```
