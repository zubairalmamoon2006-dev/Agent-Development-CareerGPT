"""Five tools. The docstrings ARE the routing logic: the agent picks tools from them,
so edit them carefully (there is no classifier)."""
from typing import Literal

from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from .config import RESUME_SMART_ENABLED
from .resume_search import search_resumes as _search_resumes_smart
from .store import search, search_companies


@tool
def search_placement_blogs(query: str, list_all: bool = False,
                           domain: Literal["any", "internship", "placement"] = "any") -> str:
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
    "placement" for full-time placements (JAF posts), "any" when the student did not say."""
    if list_all:
        where = {"domain": domain} if domain in ("internship", "placement") else None
        return search_companies("blogs", query, where=where)
    return search("blogs", query)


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
    """Resume tool body: the filtered/grouped search, or the old plain search
    when RESUME_SMART_ENABLED=0 (filters are then ignored)."""
    if RESUME_SMART_ENABLED:
        return _search_resumes_smart(query, **filters)
    return search("resumes", query)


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


ALL_TOOLS = [search_placement_blogs, search_career_booklets, search_resume_patterns,
             search_institute_policies, load_user_resume]
