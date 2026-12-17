"""Seven tools. The docstrings ARE the routing logic: the agent picks tools from them,
so edit them carefully (there is no classifier)."""
from typing import Literal

from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from .companies import tool_query, where_else
from .config import RESUME_SMART_ENABLED
from .eligibility import format_by_minor
from .internships import (internships_by_minor, list_internships, rank_internships,
                          search_internships)
from .placements import list_placements, rank_placements, search_placements
from .resume_search import search_resumes as _search_resumes_smart
from .seasons import CURRENT_SEASON, PAST_SEASONS
from .stipends import format_stipend_ranking
from .store import search, search_companies
from .store import search_resumes as _search_resumes_company_mode


def _company_search(tool_key: str, what: str, query: str, run) -> str:
    """Search under the tool's own company names. A named company this tool does not
    have is reported as missing, with the tools that do have it, instead of
    returning other firms whose text happens to look similar."""
    query, have, missing = tool_query(query, tool_key)
    if not missing:
        return run(query)
    note = "\n".join(f"NOT AVAILABLE: {n} has no {what}."
                     + (f" It is in: {where_else(n)}." if where_else(n) else "")
                     for n in missing)
    if not have:
        return (note + " Tell the student the data is not available for that season. If the word was not "
                "meant as a company, search again without it.")
    return note + "\nPassages below are not about the missing companies.\n\n" + run(query)


def _minor_set(choice: str) -> set[str]:
    return {"CS", "DS"} if choice == "CS or DS" else {choice}


@tool
def search_placement_blogs(query: str = "", list_all: bool = False,
                           domain: Literal["any", "internship", "placement"] = "any",
                           eligible_minor: Literal["none", "CS or DS", "CS", "DS", "SysCon",
                                                   "IEOR", "Robotics", "Physics"] = "none",
                           year: str = "", rank_by_stipend: bool = False,
                           min_stipend_inr: int = 0, top_n: int = 50) -> str:
    """Search placement and internship blogs and portal records of PAST seasons: 2023-24,
    2024-25 and 2025-26. It has NO 2026-27 data (this season's internships are in
    search_internship_companies, this season's placements in search_placement_companies).
    Use for: last year or earlier years, trends and growth (together with the 2026-27 tools),
    which companies visited campus in past years, their roles and pay then, shortlists, and
    recruitment timelines (when shortlisting starts, order of tests/interviews).
    Query should be a short natural-language search; write the academic year in it
    (e.g. "2025-26") when one year is meant: it is applied as a filter.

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
    if (rank_by_stipend or eligible_minor != "none") and year.strip() == CURRENT_SEASON:
        return (f"The blogs have no {CURRENT_SEASON} posts. Use search_internship_companies (rank_by_stipend / "
                f"eligible_minor) or search_placement_companies (rank_by_ctc). Blog years: {', '.join(PAST_SEASONS)}.")
    if rank_by_stipend:
        return format_stipend_ranking(max(0, min_stipend_inr), year.strip() or None,
                                      max(1, min(top_n, 300)))
    if eligible_minor != "none":
        return format_by_minor(_minor_set(eligible_minor),
                               domain if domain in ("internship", "placement") else None,
                               year.strip() or None)
    if list_all:
        where = {"domain": domain} if domain in ("internship", "placement") else None
        return search_companies("blogs", query, where=where)
    return _company_search("blogs", "posts in the blogs (past seasons)", query,
                           lambda q: search("blogs", q))


@tool
def search_internship_companies(query: str = "", list_all: bool = False, city: str = "",
                                rank_by_stipend: bool = False, min_stipend_inr: int = 0,
                                top_n: int = 50,
                                eligible_minor: Literal["none", "CS or DS", "CS", "DS", "SysCon",
                                                        "IEOR", "Robotics", "Physics",
                                                        "Statistics"] = "none") -> str:
    """Search the 2026-27 internship season's postings (IIT Bombay internship portal,
    autumn 2026, plus company information PDFs): for each posting the role, work
    location, stipend by program, accommodation, application window, CPI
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
    "Delhi NCR", a country ("Japan", "USA", "India") or "abroad". Leave empty for all.

    rank_by_stipend: set True to RANK or FILTER this season's internships by stipend
    ("highest stipends", "internships above 1 lakh"). Covers every posting, foreign pay
    converted to INR. min_stipend_inr: threshold in rupees a month (1 lakh = 100000), 0 when
    none was given. top_n: companies to return (default 50, up to 300).

    eligible_minor: set it for "which internships accept a CS / C-MInDS minor?". "DS" is the
    Data Science minor (C-MInDS). Returns every posting whose eligibility text names it."""
    if rank_by_stipend:
        return rank_internships(max(0, min_stipend_inr), max(1, min(top_n, 300)))
    if eligible_minor != "none":
        return internships_by_minor(_minor_set(eligible_minor))
    if list_all:
        return list_internships(city)
    return _company_search("internships", f"posting in the {CURRENT_SEASON} internship season", query,
                           search_internships)


@tool
def search_placement_companies(query: str = "", list_all: bool = False, city: str = "",
                               rank_by_ctc: bool = False, min_ctc_lpa: float = 0,
                               top_n: int = 50) -> str:
    """Search the 2026-27 PLACEMENT season's postings (full-time jobs; IIT Bombay placement
    portal, autumn 2026, plus company PDFs): for each posting the role, job location, annual
    CTC, bond, application window, CPI cutoff, eligible programs and departments, selection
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
    "Delhi NCR", a country ("Japan", "USA", "India") or "abroad". Leave empty for all.

    rank_by_ctc: set True to RANK or FILTER this season's placements by pay ("highest
    packages", "jobs above 40 LPA"). Covers every posting, foreign pay converted to INR.
    min_ctc_lpa: threshold in lakh rupees a year (1 crore = 100), 0 when none was given.
    top_n: companies to return (default 50, up to 300).

    These postings do not say which minors are accepted: tell the student it is not given."""
    if rank_by_ctc:
        return rank_placements(max(0, min_ctc_lpa), max(1, min(top_n, 300)))
    if list_all:
        return list_placements(city)
    return _company_search("placements", f"posting in the {CURRENT_SEASON} placement season", query,
                           search_placements)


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
def search_resume_patterns(
    query: str,
    company: str = "",
    recruitment_type: Literal["any", "internship", "placement"] = "any",
    recruitment_cycle: Literal["any", "2024-25", "2025-26", "2026-27"] = "any",
    department: str = "",
    entry_type: Literal["any", "project", "por", "professional", "research", "skills",
                        "achievement", "extracurricular", "course", "certification",
                        "publication", "hackathon", "international_exposure"] = "any",
    domain: Literal["any", "Software", "Core", "Consulting", "Analytics", "Quant", "Finance",
                    "Product Management", "FMCG", "Supply Chain", "Design", "ML-AI",
                    "Strategy"] = "any",
    year_of_internship: int = 0,
) -> str:
    """Search the anonymized resume repository: resumes of IIT Bombay students who got an
    internship or a placement, with what they listed (projects, PORs, internships, research,
    skills, achievements ...). Results are grouped by resume and each resume shows its labels
    (internship/placement, cycle, domain, company that selected the student, department).
    Use for: what projects, skills and positions of responsibility (PORs) are common for a
    domain or a company, what students selected by a company had on their resumes, and
    project/POR suggestions.

    Fill the filters the student asked about and leave the rest at their defaults; the
    search relaxes a filter by itself when too few resumes match it.
    company: the company that SELECTED the student, as the student wrote it; short forms and
        misspellings are fine ("Amex", "GS", "Quad Eye", "american express"). Example:
        "projects of students who got Goldman Sachs" -> company="Goldman Sachs".
    recruitment_type: "internship" (summer internship offers) or "placement" (full-time jobs).
    recruitment_cycle: the season, e.g. "2025-26".
    department: the student's department, e.g. "CSE", "Electrical", "Mechanical", "Chemical".
    entry_type: the resume section asked about. project; por (positions of responsibility);
        professional (internships / work experience the student did BEFORE, e.g. "what
        internships had they done"); research; skills; achievement; extracurricular; course;
        certification; publication; hackathon; international_exposure.
    domain: the role family the student was selected for, e.g. "Quant", "Consulting",
        "Software", "Analytics", "Finance", "Product Management", "Core".
    year_of_internship: year of study in which a listed internship was done (1-5), only for
        questions like "second-year internships"; 0 = any.
    Example: "What PORs did consulting interns from 2025-26 have?" -> query="positions of
    responsibility", entry_type="por", domain="Consulting", recruitment_type="internship",
    recruitment_cycle="2025-26"."""
    return search_resumes(query, company=company, recruitment_type=recruitment_type,
                          recruitment_cycle=recruitment_cycle, department=department,
                          entry_type=entry_type, domain=domain,
                          year_of_internship=year_of_internship)


def search_resumes(query: str, **filters) -> str:
    """Resume tool body: the filtered/grouped search (careergpt/resume_search.py),
    or, when RESUME_SMART_ENABLED=0, main's query-text company mode
    (store.search_resumes; the tool's filter arguments are then ignored)."""
    if RESUME_SMART_ENABLED:
        return _search_resumes_smart(query, **filters)
    return _search_resumes_company_mode(query)


@tool
def search_institute_policies(query: str) -> str:
    """Search institute rules, reports, policy pages and official notices on internships
    and placements.
    Use for: placement registration requirements, resume verification guidelines,
    eligibility, official institute processes and rules, OFFICIAL season timelines and
    calendars (internship/placement season dates, registration, resume submission and
    deadline schedules), and what may or may not be included on a resume. For any question
    about what is allowed, this source comes first and outranks a posting or a blog."""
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
