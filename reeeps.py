import asyncio
import json
import yaml
import aiohttp
from crewai.agent import Agent

# -----------------------------
# 1. Load ICP Configuration
# -----------------------------
def load_icp(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f)

# -----------------------------
# 2. Discover Companies from SerpAPI
# -----------------------------
async def discover_companies(session, icp, serpapi_key):
    # Combine keywords from ICP for the query
    keywords = " OR ".join(icp["ICP"]["keywords"])
    url = "https://serpapi.com/search"
    params = {
        "engine": "google_jobs",
        "q": keywords,
        "location": "USA",
        "api_key": serpapi_key
    }

    async with session.get(url, params=params) as resp:
        data = await resp.json()
        jobs = data.get("jobs_results", [])
        companies = {}
        for job in jobs:
            cname = job.get("company_name")
            if cname and cname not in companies:
                companies[cname] = {
                    "name": cname,
                    "domain": cname.lower().replace(" ", "") + ".com",
                    "industry": "B2B Software",  # assign based on ICP or leave dynamic
                    "employee_count": None,       # optional, unknown
                    "tech_stack": [],             # optional, leave empty
                    "signals": {"recent_hiring": True},
                    "source": ["SerpAPI"]
                }
        return list(companies.values())

# -----------------------------
# 3. Deduplicate Companies
# -----------------------------
def merge_deduplicate(companies):
    seen = set()
    result = []
    for c in companies:
        key = c.get("domain") or c.get("name")
        if key and key not in seen:
            result.append(c)
            seen.add(key)
    return result

# -----------------------------
# 4. Compute Confidence
# -----------------------------
def compute_confidence(company, icp):
    score = 0
    if company.get("industry") in icp.get("ICP", {}).get("industry", []):
        score += 0.4
    if company.get("signals", {}).get("recent_hiring"):
        score += 0.6  # hiring signal is the main dynamic factor
    if any(tech in company.get("tech_stack", []) for tech in icp.get("Signals", {}).get("tech_stack", [])):
        score += 0.1
    return round(min(score, 1.0), 2)

# -----------------------------
# 5. Main ProspectSearchAgent
# -----------------------------
class ProspectSearchAgent(Agent):
    async def run_agent(self, icp_file, serpapi_key):
        icp = load_icp(icp_file)
        all_companies = []

        async with aiohttp.ClientSession() as session:
            # Discover companies dynamically from SerpAPI
            companies = await discover_companies(session, icp, serpapi_key)
            all_companies.extend(companies)

        # Deduplicate and compute confidence
        deduped = merge_deduplicate(all_companies)
        for c in deduped:
            c["confidence"] = compute_confidence(c, icp)

        # Save structured JSON output
        with open("output.json", "w") as f:
            json.dump(deduped, f, indent=2)
        print(f"Processed {len(deduped)} companies. Output saved to output.json")

# -----------------------------
# 6. Run Example
# -----------------------------
if __name__ == "__main__":
    ICP_FILE = "icp.yaml"
    SERPAPI_KEY = "df314987b2901593bf3c7b97dec395614f456273eafe3fc700838f3899cf35c6"

    agent = ProspectSearchAgent(
        role="B2B Prospect Finder",
        goal="Automatically discover USA companies matching ICP keywords with hiring signals",
        backstory="I help sales and marketing teams discover potential leads efficiently."
    )

    asyncio.run(agent.run_agent(ICP_FILE, SERPAPI_KEY))
