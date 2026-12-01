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
import time
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from jobspy import scrape_jobs
import pandas as pd
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==============================================================================
# 1. CONFIGURATION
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
SEARCH_RADIUS_MILES = 50
MIN_SALARY = 105000  # Annualized USD floor
HOURS_OLD = 30
RESULTS_PER_TERM = 15
HIRINGCAFE_WORKERS = 3
MCP_PROTOCOL_VERSION = "2025-03-26"

# Minimum Gemini fit score (1-10) required for a job to make your email digest
MIN_FIT_SCORE = 6
MAX_JOBS_TO_SCORE = 30  # Caps batch size to keep API calls fast and within free limits

BROAD_TITLES = {
    "senior research analyst",
    "data scientist",
    "research scientist",
    "data engineer",
}
DOMAIN_RE = re.compile(
    r"\b(health|healthcare|clinical|pharma|pharmaceutical|biotech|biopharma|medical|hospital|epidemiolog|biostat|heor|outcomes|patient|life sciences|therapeutics|oncology|payer|medicare|medicaid)\b",
    re.IGNORECASE,
)

HYBRID_RE = re.compile(r"\bhybrid\b|\b[2-4] days\b|flexible on-site", re.IGNORECASE)
HIRINGCAFE_MCP_URL = "https://hiringcafe.com/api/mcp"
NY_TZ = ZoneInfo("America/New_York")
HC_HEADING_RE = re.compile(r"^###\s+\[([^\]]+)\]\((https?://[^\s)]+)\)")


# ==============================================================================
# 2. PYDANTIC SCHEMA FOR GEMINI STRUCTURED OUTPUT
# ==============================================================================
class JobFitEvaluation(BaseModel):
    job_index: int = Field(description="The exact integer index of the job from the input list.")
    fit_score: int = Field(description="Fit score from 1 (poor fit) to 10 (ideal match for resume and goals).")
    why_it_fits: str = Field(description="One concise sentence explaining why this role matches or misses the candidate's background.")


class BatchEvaluationResult(BaseModel):
    evaluations: list[JobFitEvaluation]


# ==============================================================================
# 3. HTTP SESSION & HELPERS
# ==============================================================================
def build_http_session() -> requests.Session:
    """Create an HTTP Session with retries and backoff on transient errors."""
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def safe_url(raw_url: object) -> str:
    """Allow only http(s) URLs."""
    if raw_url is None or pd.isna(raw_url):
        return ""
    url = str(raw_url).strip()
    if not url or url.lower() == "nan":
        return ""
    return url if url.lower().startswith(("http://", "https://")) else ""


def clean_str(val: object, default: str = "") -> str:
    """Safely convert values to stripped strings without leaking 'nan'."""
    if val is None or pd.isna(val):
        return default
    text = str(val).strip()
    return default if (not text or text.lower() == "nan") else text


def annualize_salary(amount: object, interval: object) -> float | None:
    """Convert hourly/daily/weekly/monthly pay rates into annual estimates."""
    val = pd.to_numeric(amount, errors="coerce")
    if pd.isna(val):
        return None
    numeric_val = float(val)
    freq = "yearly" if pd.isna(interval) else str(interval).strip().lower()
    if not freq:
        freq = "yearly"

    multipliers = {
        "yearly": 1.0,
        "annual": 1.0,
        "annually": 1.0,
        "monthly": 12.0,
        "weekly": 52.0,
        "daily": 260.0,
        "hourly": 2080.0,
    }
    factor = multipliers.get(freq)
    return numeric_val * factor if factor is not None else None


# ==============================================================================
# 4. HIRINGCAFE MCP FETCHER
# ==============================================================================
def initialize_mcp_session(
    session: requests.Session, base_headers: dict[str, str]
) -> dict[str, str]:
    """Run the MCP initialize handshake and capture session headers."""
    headers = dict(base_headers)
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
        session_id = resp.headers.get("Mcp-Session-Id") or resp.headers.get(
            "mcp-session-id"
        )
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        if resp.ok and resp.text.strip():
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
                            headers["MCP-Protocol-Version"] = res["protocolVersion"]

            session.post(
                HIRINGCAFE_MCP_URL,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=headers,
                timeout=10,
            )
    except Exception as exc:
        print(f"[HiringCafe] MCP handshake warning: {exc}")

    return headers


def parse_hiringcafe_markdown(md_text: str) -> list[dict[str, object]]:
    """Parse HiringCafe's Markdown job list into structured rows."""
    if "No jobs matched that search" in md_text:
        return []

    rows: list[dict[str, object]] = []
    blocks = re.split(r"(?=^###\s+\[)", md_text, flags=re.MULTILINE)

    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue

        match = HC_HEADING_RE.match(lines[0])
        if not match:
            continue

        title = clean_str(match.group(1), "Untitled Role")
        url = safe_url(match.group(2))
        company = "Unknown"
        location = PRIMARY_LOCATION
        block_text = " ".join(lines)

        for line in lines[1:]:
            clean_line = line.lstrip("-*• ").strip()
            low = clean_line.lower()
            if low.startswith("company:"):
                company = clean_str(clean_line.split(":", 1)[1], "Unknown")
            elif low.startswith("location:"):
                location = clean_str(clean_line.split(":", 1)[1], PRIMARY_LOCATION)
            elif company == "Unknown" and "**" in clean_line:
                bold_match = re.search(r"\*\*([^*]+)\*\*", clean_line)
                if bold_match:
                    company = clean_str(bold_match.group(1), "Unknown")
                    remainder = clean_line.replace(bold_match.group(0), "").strip(" -|•")
                    if remainder and len(remainder) < 80:
                        location = remainder

        rows.append({
            "Source": "HiringCafe",
            "Company": company,
            "Title": title,
            "Location": location,
            "Annual_Max_Salary": None,
            "URL": url,
            "_context": block_text,
        })

    return rows


def parse_mcp_payload(
    raw_json: str, term: str, expected_id: str
) -> list[dict[str, object]]:
    """Parse JSON-RPC responses from HiringCafe."""
    parsed = json.loads(raw_json)
    messages = parsed if isinstance(parsed, list) else [parsed]
    rows: list[dict[str, object]] = []

    for msg in messages:
        if not isinstance(msg, dict) or msg.get("id") != expected_id:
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
            rows.extend(parse_hiringcafe_markdown(text_val))

    return rows


def fetch_hiring_cafe_one_term(
    headers: dict[str, str],
    base_payload: dict[str, object],
    term: str,
) -> tuple[list[dict[str, object]], bool]:
    """Query HiringCafe for one search term."""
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
    """Fetch HiringCafe matches concurrently across all search terms."""
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    with build_http_session() as init_session:
        headers = initialize_mcp_session(init_session, base_headers)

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
# 5. JOBSPY FETCHER (INDEED + LINKEDIN)
# ==============================================================================
def fetch_jobspy_jobs() -> tuple[pd.DataFrame, int]:
    """Fetch recent roles from Indeed and LinkedIn via JobSpy."""
    frames: list[pd.DataFrame] = []
    failures = 0

    for term in SEARCH_TERMS:
        try:
            df = scrape_jobs(
                site_name=["indeed", "linkedin"],
                search_term=term,
                location=PRIMARY_LOCATION,
                distance=SEARCH_RADIUS_MILES,
                results_wanted=RESULTS_PER_TERM,
                hours_old=HOURS_OLD,
                fetch_description=False,
                verbose=0,
            )
            if df is not None and not df.empty:
                frames.append(df)
            time.sleep(1.5)
        except Exception as exc:
            failures += 1
            print(f"[JobSpy] Query failed for '{term}': {exc}")

    if not frames:
        return pd.DataFrame(), failures

    raw = pd.concat(frames, ignore_index=True)
    needed_cols = [
        "site",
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

    has_desc = desc_str.str.strip() != ""
    hybrid_mask = (~has_desc) | combined_text.str.contains(HYBRID_RE, na=False)
    filtered = aligned[hybrid_mask].copy()

    if filtered.empty:
        return pd.DataFrame(), failures

    annualized = [
        annualize_salary(amt, interval)
        for amt, interval in zip(filtered["max_amount"], filtered["interval"])
    ]

    result_df = pd.DataFrame({
        "Source": [clean_str(s, "JobSpy").title() for s in filtered["site"]],
        "Company": [clean_str(c, "Unknown") for c in filtered["company"]],
        "Title": [clean_str(t, "Untitled Role") for t in filtered["title"]],
        "Location": [clean_str(loc, PRIMARY_LOCATION) for loc in filtered["location"]],
        "Annual_Max_Salary": annualized,
        "URL": [safe_url(u) for u in filtered["job_url"]],
        "_context": (
            filtered["title"].fillna("").astype(str)
            + " "
            + filtered["company"].fillna("").astype(str)
            + " "
            + filtered["description"].fillna("").astype(str)
        ),
    })
    return result_df, failures


# ==============================================================================
# 6. CLEANING, DOMAIN FILTER & DEDUPLICATION
# ==============================================================================
def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, enforce health/pharma relevance on broad titles, and filter pay."""
    if df.empty:
        return df

    work = df.copy()
    work["Source"] = [clean_str(s, "Unknown") for s in work["Source"]]
    work["Company"] = [clean_str(c, "Unknown") for c in work["Company"]]
    work["Title"] = [clean_str(t, "Untitled Role") for t in work["Title"]]
    work["Location"] = [clean_str(l, PRIMARY_LOCATION) for l in work["Location"]]
    work["URL"] = [safe_url(u) for u in work["URL"]]
    work["_context"] = work.get("_context", pd.Series("", index=work.index)).fillna("")

    work["_norm_url"] = work["URL"].str.lower()
    work["_norm_company"] = work["Company"].str.lower()
    work["_norm_title"] = work["Title"].str.lower()
    work["_norm_loc"] = work["Location"].str.lower()

    has_url = work["_norm_url"] != ""
    with_url = work[has_url].drop_duplicates(subset=["_norm_url"])
    without_url = work[~has_url].drop_duplicates(
        subset=["_norm_company", "_norm_title", "_norm_loc"]
    )
    deduped = pd.concat([with_url, without_url], ignore_index=True)
    deduped = deduped.drop_duplicates(subset=["_norm_company", "_norm_title"])

    def is_relevant_domain(row: pd.Series) -> bool:
        title_low = row["_norm_title"]
        is_broad = any(bt in title_low for bt in BROAD_TITLES)
        if not is_broad:
            return True
        haystack = f"{row['Title']} {row['Company']} {row['_context']}"
        return bool(DOMAIN_RE.search(haystack))

    deduped = deduped[deduped.apply(is_relevant_domain, axis=1)]

    salaries = pd.to_numeric(deduped["Annual_Max_Salary"], errors="coerce")
    filtered = deduped[salaries.isna() | (salaries >= MIN_SALARY)]

    return filtered.drop(
        columns=["_norm_url", "_norm_company", "_norm_title", "_norm_loc"],
        errors="ignore",
    ).reset_index(drop=True)


# ==============================================================================
# 7. GEMINI SEMANTIC RESUME SCORING
# ==============================================================================
def score_jobs_with_gemini(
    df: pd.DataFrame, api_key: str, resume_summary: str
) -> pd.DataFrame:
    """Use Gemini 2.5 Flash to score candidate jobs against your resume summary."""
    if df.empty:
        return df

    candidates = df.head(MAX_JOBS_TO_SCORE).copy().reset_index(drop=True)
    job_snippets = []
    for idx, row in candidates.iterrows():
        context_preview = clean_str(row.get("_context", ""))[:600]
        job_snippets.append(
            f"Index {idx}: Title='{row['Title']}' | Company='{row['Company']}' | "
            f"Location='{row['Location']}' | Details='{context_preview}'"
        )

    prompt = f"""You are an expert career advisor in health economics (HEOR), biostatistics, and healthcare data science.
Evaluate each job listing below against the candidate's resume summary and career goals.

CANDIDATE RESUME & PREFERENCES:
{resume_summary}

JOB LISTINGS:
{chr(10).join(job_snippets)}

Score each job from 1 to 10 (where 8-10 is an ideal fit for their Master's in Statistics, 3 years of experience, health/pharma research focus, and work-life balance; 6-7 is a solid match; 1-5 is too junior, too senior/director-level, wrong domain, or poor fit).
Provide a crisp, specific 1-sentence reason for each score."""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BatchEvaluationResult,
                temperature=0.2,
            ),
        )
        parsed = BatchEvaluationResult.model_validate_json(response.text)
        eval_map = {item.job_index: item for item in parsed.evaluations}

        scores = []
        reasons = []
        for idx in range(len(candidates)):
            ev = eval_map.get(idx)
            if ev:
                scores.append(ev.fit_score)
                reasons.append(clean_str(ev.why_it_fits, "Matched search criteria."))
            else:
                scores.append(6)
                reasons.append("Matched domain and title criteria.")

        candidates["Fit_Score"] = scores
        candidates["Why_It_Fits"] = reasons

        # Filter out low-scoring roles and sort highest fit first
        qualified = candidates[candidates["Fit_Score"] >= MIN_FIT_SCORE].copy()
        qualified = qualified.sort_values(by="Fit_Score", ascending=False)
        return qualified.drop(columns=["_context"], errors="ignore").reset_index(drop=True)

    except Exception as exc:
        # Fallback: if Gemini API hits a transient error, still send un-scored matches
        print(f"[Gemini] Scoring warning (sending unfiltered matches): {exc}")
        candidates["Fit_Score"] = "-"
        candidates["Why_It_Fits"] = "Matched title and domain criteria (AI scoring unavailable)."
        return candidates.drop(columns=["_context"], errors="ignore").reset_index(drop=True)


# ==============================================================================
# 8. EMAIL DELIVERY
# ==============================================================================
def send_email_digest(
    df: pd.DataFrame,
    sender_email: str,
    app_password: str,
    recipient_email: str,
) -> None:
    """Send plain-text and HTML-escaped job digest over verified TLS SMTP."""
    now_ny = datetime.now(NY_TZ)
    today_str = now_ny.strftime("%b %d")
    days_back = max(1, (HOURS_OLD + 23) // 24)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Tailored HEOR & Research Digest ({len(df)} Roles) - {today_str}"
    msg["From"] = sender_email
    msg["To"] = recipient_email

    header_line = (
        f"Top Resume-Matched Roles - NYC & NJ (${MIN_SALARY:,}+ target) - {today_str}"
    )
    rows_html: list[str] = []
    plain_lines: list[str] = [header_line, ""]

    for r in df.itertuples(index=False):
        score_str = f"{r.Fit_Score}/10" if str(r.Fit_Score) != "-" else "-"
        source = clean_str(r.Source, "Unknown")
        company = clean_str(r.Company, "Unknown")
        title = clean_str(r.Title, "Untitled Role")
        location = clean_str(r.Location, PRIMARY_LOCATION)
        why = clean_str(r.Why_It_Fits, "")
        link = safe_url(r.URL)

        apply_cell = (
            f'<a href="{escape(link, quote=True)}">Open Role</a>' if link else "N/A"
        )
        rows_html.append(
            "<tr>"
            + "".join(
                f"<td>{escape(v)}</td>"
                for v in (score_str, source, company, title, location, why)
            )
            + f"<td>{apply_cell}</td></tr>"
        )
        plain_lines.append(
            f"- [{score_str} | {source}] {title} at {company} ({location}) - {why} -> {link or 'N/A'}"
        )

    html_table = (
        '<table border="1" cellpadding="6">'
        "<tr><th>Fit</th><th>Source</th><th>Company</th><th>Title</th>"
        "<th>Location</th><th>Why It Fits</th><th>Apply</th></tr>"
        + "".join(rows_html)
        + "</table>"
    )

    html_body = f"""\
<html>
  <body style="font-family: Arial, sans-serif; color: #222;">
    <h3>Top Resume-Matched Hybrid Roles - NYC &amp; NJ (${MIN_SALARY:,}+ target)</h3>
    <p>Roles matched within roughly the past {days_back} day(s) ({HOURS_OLD}h lookback) and scored against your resume:</p>
    {html_table}
  </body>
</html>
"""

    msg.attach(MIMEText("\n".join(plain_lines), "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    tls_context = ssl.create_default_context()
    with smtplib.SMTP_SSL(
        "smtp.gmail.com", 465, context=tls_context, timeout=20
    ) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)

    print(f"Digest sent with {len(df)} tailored roles.")


# ==============================================================================
# 9. MAIN ENTRY POINT
# ==============================================================================
def main() -> None:
    """Coordinate scraping, filtering, Gemini resume scoring, and email delivery."""
    sender_email = os.environ["EMAIL_USER"]
    app_password = os.environ["EMAIL_PASS"]
    recipient_email = os.environ["EMAIL_TO"]
    gemini_api_key = os.environ["GEMINI_API_KEY"]
    resume_summary = os.environ["RESUME_SUMMARY"]

    hc_df, hc_failures = fetch_hiring_cafe_jobs()
    js_df, js_failures = fetch_jobspy_jobs()

    print(
        f"[Summary] HiringCafe: {len(hc_df)} rows ({hc_failures}/{len(SEARCH_TERMS)} failed) | "
        f"JobSpy: {len(js_df)} rows ({js_failures}/{len(SEARCH_TERMS)} failed)"
    )

    both_failed = (hc_failures >= len(SEARCH_TERMS) and hc_df.empty) and (
        js_failures >= len(SEARCH_TERMS) and js_df.empty
    )
    if both_failed:
        raise SystemExit(1)

    combined = pd.concat([hc_df, js_df], ignore_index=True)
    matches = clean_and_filter(combined)

    if matches.empty:
        print("No matching roles found before resume scoring.")
        return

    tailored_matches = score_jobs_with_gemini(matches, gemini_api_key, resume_summary)

    if tailored_matches.empty:
        print(f"No roles scored {MIN_FIT_SCORE}/10 or higher against your resume.")
        return

    send_email_digest(tailored_matches, sender_email, app_password, recipient_email)


if __name__ == "__main__":
    main()
