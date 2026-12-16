"""Seven tools. The docstrings ARE the routing logic: the agent picks tools from them,
so edit them carefully (there is no classifier)."""
from typing import Literal

from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from .eligibility import format_by_minor
from .internships import list_internships, search_internships
from .placements import list_placements, search_placements
from .stipends import format_stipend_ranking
from .store import search, search_companies, search_resumes


@tool
def search_placement_blogs(query: str = "", list_all: bool = False,
                           domain: Literal["any", "internship", "placement"] = "any",
                           eligible_minor: Literal["none", "CS or DS", "CS", "DS", "SysCon",
                                                   "IEOR", "Robotics", "Physics"] = "none",
                           year: str = "", rank_by_stipend: bool = False,
                           min_stipend_inr: int = 0, top_n: int = 50) -> str:
    """Search placement and internship blogs and portal records (current and previous years).
    Use for: which companies visit campus, roles offered, job descriptions, domains a company
    hires for, recruitment timelines (when shortlisting starts, order of tests/interviews),
    stipend or compensation. Query should be a short natural-language search.

    list_all: set True for list or enumeration questions that ask for MANY companies, such as
    "which firms offer quant internships?", "list all companies hiring for data science",
    "what consulting firms come to campus?". It searches a much wider pool and returns one
    passage per distinct company (up to 25 companies) instead of the top 10 passages.
    Leave False for questions about one named company or one specific fact.

    domain: only used with list_all. "internship" for summer internships (IAF posts),
    "placement" for full-time placements (JAF posts), "any" when the student did not say.

    eligible_minor: set it for questions about WHO MAY APPLY by minor, such as "which
    companies require / accept a CS or C-MInDS minor?", "can a DS minor student apply to
    ...?". "DS" means the Data Science minor (C-MInDS / CMInDS). "CS or DS" when the student
    names both or says "CS/CMInDS minor". This skips the semantic search and scans the
    "Open For" field of every IAF/JAF post, so it returns the COMPLETE list of matching
    companies, grouped by Quant / Software, AI/ML & data / Other. Combine with domain (and
    year, e.g. "2025-26", only if the student named one). The query is then ignored.

    rank_by_stipend: set True for questions that RANK or FILTER internships by stipend
    amount, such as "highest stipends", "top paying internships", "hierarchical order of
    stipends", "which internships pay above 1 lakh", "stipends more than 50k". This skips
    the semantic search and scans the stipend of EVERY internship post, converts foreign
    currencies (USD, EUR, HKD, ...) to INR a month, and ranks companies by their highest
    offer. min_stipend_inr: the threshold in rupees a month (1 lakh = 100000, 50k = 50000);
    0 when the student gave none. top_n: how many companies to return (default 50; raise it,
    e.g. to 300, when the student asks for the full list). Combine with year only if the
    student named one. Not for the stipend of one named company: search for it instead."""
    if rank_by_stipend:
        return format_stipend_ranking(max(0, min_stipend_inr), year.strip() or None,
                                      max(1, min(top_n, 300)))
    if eligible_minor != "none":
        minors = {"CS", "DS"} if eligible_minor == "CS or DS" else {eligible_minor}
        return format_by_minor(minors,
                               domain if domain in ("internship", "placement") else None,
                               year.strip() or None)
    if list_all:
        where = {"domain": domain} if domain in ("internship", "placement") else None
        return search_companies("blogs", query, where=where)
    return search("blogs", query)


@tool
def search_internship_companies(query: str = "", list_all: bool = False, city: str = "") -> str:
    """Search the 2026-27 internship season's postings (IIT Bombay internship portal,
    autumn 2026, plus company information PDFs): for each posting the role, work
    location, stipend by program, accommodation, application open/close dates, CPI
    cutoff, eligible programs and departments, selection process, job description and
    benefits; and company information for some firms.
    Use for any question about internships in the CURRENT 2026-27 season, and for a named
    company's internship (put the company name in the query). Results come back one block
    per posting, always with its overview and eligibility.
    Holds only 2026-27 postings: no earlier years, shortlists, test or interview
    schedules, or student experiences.

    list_all: set True for questions that ask for MANY postings or companies, such as
    "which internships are in Singapore?", "which firms offer quant internships this
    season?", "list all design internships". It returns EVERY posting, one line per company
    with each role, location, stipend, CPI cutoff and deadline, instead of the best 5.
    The query is then ignored. Leave False for one named company or one specific fact.

    city: only used with list_all, when the student names a place: a city ("Mumbai"),
    "Delhi NCR", a country ("Japan", "USA", "India") or "abroad". Leave empty for all."""
    if list_all:
        return list_internships(city)
    return search_internships(query)


@tool
def search_placement_companies(query: str = "", list_all: bool = False, city: str = "") -> str:
    """Search the 2026-27 PLACEMENT season's postings (full-time jobs; IIT Bombay placement
    portal, autumn 2026, plus company PDFs): for each posting the role, job location, annual
    CTC, bond, application deadline, CPI cutoff, eligible programs and departments, selection
    process and job description; and a company profile for some firms.
    Use for any question about full-time placements in the CURRENT 2026-27 season, and for a
    named company's placement (put the company name in the query). Results come back one block
    per posting, always with its overview and eligibility.
    Full-time jobs only (for internships use search_internship_companies). Holds only 2026-27
    postings: no earlier years, shortlists, test or interview schedules, or student experiences.

    list_all: set True for questions that ask for MANY postings or companies, such as
    "which companies are hiring in Pune?", "which firms offer quant roles for placement this
    season?", "list all design jobs". It returns EVERY posting, one line per company with each
    role, location and CTC, instead of the best 5. The query is then ignored. Leave False for
    one named company or one specific fact.

    city: only used with list_all, when the student names a place: a city ("Mumbai"),
    "Delhi NCR", a country ("Japan", "USA", "India") or "abroad". Leave empty for all."""
    if list_all:
        return list_placements(city)
    return search_placements(query)


@tool
def search_career_booklets(query: str) -> str:
    """Search Career Cell booklets (Internship Guide 101, Placement Blue Book, University
    Internship Booklet, GRAD Booklet, Core Internship Preparation Booklet).
    Use for: preparation guidance by domain, expected skills, resume tips, interview advice,
    research internships, higher-studies guidance, and a broad overview of how the process
    works. For OFFICIAL season dates, timelines and deadline schedules, use
    search_institute_policies instead."""
    return search("booklets", query)


@tool
def search_resume_patterns(query: str) -> str:
    """Search the anonymized resume repository for patterns by domain.
    Use for: what projects, skills and positions of responsibility (PORs) are common for a
    domain (data, consulting, finance, software, core), and project/POR suggestions.
    For a named company ("projects for an Amex internship"), put the company name in the
    query: results then come from that company's own resumes, one group per domain it
    hired for (e.g. Analytics AND Software).
    Keep the student's year (e.g. 2025-26), "internship" or "placement", and domain words in
    the query: they are applied as filters on the resumes searched. Do NOT add a year,
    domain or internship/placement word the student did not use: for a named company,
    leaving out domain words returns every domain it hires into."""
    return search_resumes(query)


@tool
def search_institute_policies(query: str) -> str:
    """Search institute rules, reports, policy pages and official notices on internships
    and placements.
    Use for: placement registration requirements, resume verification guidelines,
    eligibility, official institute processes and rules, OFFICIAL season timelines and
    calendars (internship/placement season dates, registration, resume submission and
    deadline schedules), and what may or may not be included on a resume."""
    return search("policies", query)


@tool
def load_user_resume(runtime: ToolRuntime) -> Command:
    """Load the student's uploaded resume for this session so advice can be personalized.
    Call ONLY when the student asks for feedback or suggestions based on their own resume.
    Takes no arguments. Reports whether a resume was found."""
    text = (runtime.state.get("uploaded_resume_text") or "").strip()
    if not text:
        return Command(update={"messages": [ToolMessage(
            "No resume uploaded in this session. Ask the student to upload one.",
            tool_call_id=runtime.tool_call_id)]})
    return Command(update={
        "resume_loaded": True,  # flips the prompt to resume-aware mode (see middleware)
        "messages": [ToolMessage("Resume loaded. You may now reference it.",
                                 tool_call_id=runtime.tool_call_id)],
    })


ALL_TOOLS = [search_placement_blogs, search_internship_companies, search_placement_companies,
             search_career_booklets, search_resume_patterns, search_institute_policies,
             load_user_resume]
