
import argparse
import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

import requests
from bs4 import BeautifulSoup
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from tenacity import retry, stop_after_attempt, wait_exponential


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "admissions.db"
MODEL_NAME = "gemini-2.5-flash"
TEMPERATURE = 0
UNIVERSITY_URL = "https://takshashilauniv.ac.in/"
MAX_HISTORY_MESSAGES = 12
app_logger = logging.getLogger("admissions.app")

TRANSPORT_SQL = "SELECT bus_no, route_name FROM transport_routes ORDER BY bus_no;"
DEPARTMENT_LIST_SQL = "SELECT DISTINCT school FROM courses ORDER BY school;"
TRANSPORT_KEYWORDS = (
    "transport",
    "bus",
    "route",
    "routes",
    "பஸ்",
    "பேருந்து",
    "போக்குவரத்து",
    "बस",
    "रूट",
    "परिवहन",
    "బస్",
    "రవాణా",
    "ಬಸ್",
)

COURSE_SELECT_COLUMNS = "school, program, duration_years, course_fees, eligibility"
COURSE_INTENT_WORDS = (
    "course",
    "courses",
    "cost",
    "program",
    "programs",
    "degree",
    "fees",
    "fee",
    "price",
    "eligibility",
    "duration",
    "details",
    "detailes",
    "admission",
    "admissions",
    "agri",
    "agriculture",
    "agricultural",
)
QUESTION_STOPWORDS = {
    "a",
    "about",
    "admission",
    "admissions",
    "all",
    "an",
    "and",
    "any",
    "are",
    "available",
    "availability",
    "college",
    "course",
    "courses",
    "cost",
    "degree",
    "detail",
    "details",
    "detailes",
    "do",
    "does",
    "duration",
    "eligibility",
    "fee",
    "fees",
    "for",
    "give",
    "has",
    "have",
    "how",
    "in",
    "info",
    "information",
    "is",
    "iruka",
    "list",
    "me",
    "much",
    "of",
    "offer",
    "offered",
    "offers",
    "program",
    "programs",
    "price",
    "requirement",
    "requirements",
    "show",
    "takshashila",
    "tell",
    "the",
    "there",
    "university",
    "what",
    "which",
    "with",
}
DEGREE_WORDS = {
    "ba",
    "bba",
    "bca",
    "bcom",
    "bfa",
    "blis",
    "bpa",
    "bsc",
    "bsw",
    "btech",
    "m",
    "ma",
    "mba",
    "mbbs",
    "mca",
    "mcom",
    "mlis",
    "msc",
    "msw",
    "mtech",
    "ph",
    "phd",
    "tech",
}
QUESTION_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\bdeoartment\b", "department"),
    (r"\bdepartmant\b", "department"),
    (r"\bdeparment\b", "department"),
    (r"\bdept\b", "department"),
    (r"\bdepts\b", "departments"),
    (r"\bpsycology\b", "psychology"),
    (r"\bpyschology\b", "psychology"),
    (r"\bpsychlogy\b", "psychology"),
    (r"\bphycology\b", "psychology"),
    (r"\bbehavioural\b", "behavioral"),
)
DEGREE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bb[\s.\-]*tech\b", "(REPLACE(LOWER(program),'.','') LIKE '%btech%' OR REPLACE(LOWER(program),'.','') LIKE '%b tech%')"),
    (r"\bb[\s.\-]*sc\b", "REPLACE(LOWER(program),'.','') LIKE '%bsc%'"),
    (r"\bb[\s.\-]*a\b", "(REPLACE(LOWER(program),'.','') LIKE '%ba %' OR REPLACE(LOWER(program),'.','') LIKE 'ba %')"),
    (r"\bb[\s.\-]*c[\s.\-]*a\b", "REPLACE(LOWER(program),'.','') LIKE '%bca%'"),
    (r"\bb[\s.\-]*b[\s.\-]*a\b", "REPLACE(LOWER(program),'.','') LIKE '%bba%'"),
    (r"\bb[\s.\-]*com\b", "(REPLACE(LOWER(program),'.','') LIKE '%bcom%' OR LOWER(program) LIKE '%b com%')"),
    (r"\bb[\s.\-]*f[\s.\-]*a\b", "REPLACE(LOWER(program),'.','') LIKE '%bfa%'"),
    (r"\bb[\s.\-]*p[\s.\-]*a\b", "REPLACE(LOWER(program),'.','') LIKE '%bpa%'"),
    (r"\bb[\s.\-]*s[\s.\-]*w\b", "REPLACE(LOWER(program),'.','') LIKE '%bsw%'"),
    (r"\bblis\b", "REPLACE(LOWER(program),'.','') LIKE '%blis%'"),
    (r"\bm[\s.\-]*tech\b", "(REPLACE(LOWER(program),'.','') LIKE '%mtech%' OR REPLACE(LOWER(program),'.','') LIKE '%m tech%')"),
    (r"\bm[\s.\-]*sc\b", "REPLACE(LOWER(program),'.','') LIKE '%msc%'"),
    (r"\bm[\s.\-]*a\b", "(REPLACE(LOWER(program),'.','') LIKE '%ma %' OR REPLACE(LOWER(program),'.','') LIKE 'ma %')"),
    (r"\bm[\s.\-]*com\b", "(REPLACE(LOWER(program),'.','') LIKE '%mcom%' OR LOWER(program) LIKE '%m com%')"),
    (r"\bm[\s.\-]*b[\s.\-]*a\b", "(LOWER(program) LIKE '%business administration%' OR LOWER(program) LIKE '%mba%')"),
    (r"\bm[\s.\-]*c[\s.\-]*a\b", "(LOWER(program) LIKE '%master of computer applications%' OR LOWER(program) LIKE '%mca%')"),
    (r"\bm[\s.\-]*s[\s.\-]*w\b", "LOWER(program) LIKE '%social work%'"),
    (r"\bmlis\b", "LOWER(program) LIKE '%library and information%'"),
    (r"\bmbbs\b", "(LOWER(program) LIKE '%mbbs%' OR LOWER(program) LIKE '%medical sciences%')"),
    (r"\bph[\s.\-]*d\b", "LOWER(program) LIKE '%phd%'"),
)
SUBJECT_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\bpsych(?:ology|ological)?\b|\bbehavioral\b",
        "(LOWER(program) LIKE '%psychology%' OR LOWER(program) LIKE '%behavioral%')",
    ),
    (
        r"\bagri(?:culture|cultural)?\b",
        "LOWER(school) LIKE '%agricultural%'",
    ),
)
BUSINESS_RULES = """
── INTENT ROUTING ──
- CRITICAL: Any question about whether a specific course/program exists ("do you have X?", "is X available?", "do you offer X?") → always intent "sql", query courses table. Never answer program-existence questions with intent "chat".
- Greetings, thanks, or general admissions questions needing no table lookup → intent "chat", sql null.
- Application/registration fee (INR 3000), admissions status, how to apply/enroll → intent "chat", sql null; answer directly.
- Location questions → give university address and Google Maps link directly.
- Keep responses multilingual: reply in the same language as the user.

── DATA SOURCES ──
- Use only the database schema for course, hostel, scholarship, and transport facts.
- "college" and "school" are synonyms — search the school column when user says "college".
- Transport: always SELECT bus_no, route_name FROM transport_routes ORDER BY bus_no;
- Prefer case-insensitive matching: LOWER(column) LIKE '%value%' for all text searches.
- CRITICAL: The school column stores values like "School of Humanities", "School of Computer Science", etc. The word "Takshashila" only appears in "Takshashila Medical College". When a user mentions "Takshashila University" in their question (e.g. "MA Tamil at Takshashila University"), they mean the whole university — NEVER add AND LOWER(school) LIKE '%takshashila%' as a filter unless they are specifically asking about Takshashila Medical College.

── PLACEMENTS ──
- Query placements table joined with courses for all placement questions (companies, packages, roles, hiring).
- salary_package is in INR/year. Convert to LPA: salary_package / 100000 (e.g. 500000 = 5 LPA).
- Data range: September 2024 – March 2025 (2024-25 academic year) only. NO records exist for 2026.
- "This year" / "current year" placements → query year 2025 using strftime('%Y', campus_drive_date) = '2025'.
- If user asks specifically for "2026" placements → intent "chat", sql null; respond: "Placement data for 2026 is not yet available. Current data covers the 2024-25 academic year (up to March 2025). Please contact the university for the latest updates."
- If placement query returns 0 rows, always explain data is only available up to March 2025 and direct user to contact the university for 2025-26 updates.

── COURSE COUNTS ──
- "How many courses / total programs?" → SELECT COUNT(*) as total FROM courses;
- "Overview / list courses by school?" → SELECT school, COUNT(*) as total_programs FROM courses GROUP BY school ORDER BY school;
- Only list individual program names when user asks about a specific school or subject. Never enumerate all 100+ courses in one response.
- "Newly launched / new programs?" → SELECT school, program FROM courses ORDER BY school, program; (note: no launch-date column in DB).

── PhD RULES ──
- "PhD" alone → LOWER(program) LIKE '%phd%'
- "PhD Full Time / PhD FT / PhD F <subject>" → LOWER(program) LIKE '%phd f%' AND subject keyword. "f" = Full Time in DB.
- "PhD Part Time / PhD PT / PhD P <subject>" → LOWER(program) LIKE '%phd p%' AND subject keyword. "p" = Part Time in DB.
- When listing all PhDs (no subject filter): no LIMIT clause. Always return both Full Time and Part Time variants for each subject.

── PROGRAM NAME SEARCH ──
- CRITICAL: Degree abbreviations are stored in the DB in SHORT FORM only — never expanded. Examples:
    "MA Tamil" is stored as "MA Tamil" NOT "Master of Arts Tamil"
    "MSc Physics" is stored as "MSc Physics" NOT "Master of Science Physics"
    "BTech CSE" is stored as "B Tech ..." NOT "Bachelor of Technology ..."
    "BSc Maths" is stored as "BSc Maths" NOT "Bachelor of Science Maths"
  Always match using the abbreviated form patterns below. NEVER use LIKE '%master of arts%', LIKE '%master of science%', LIKE '%bachelor of technology%', etc.
- DB stores names WITHOUT dots ("BSc Maths", "B Tech CSE", "B Com"). Always strip dots: REPLACE(LOWER(program),'.','') LIKE '%prefix%'.
- Keyword matching: extract every meaningful word (skip: and, of, in, the, for, a, an, with), join with OR. Any keyword match returns the course.
  e.g. "cardiac perfusion" → LOWER(program) LIKE '%cardiac%' OR LOWER(program) LIKE '%perfusion%'
- Degree prefix + subject: AND between the prefix condition and the keyword OR-block.
  e.g. "BSc cardiac" → REPLACE(LOWER(program),'.','') LIKE '%bsc%' AND LOWER(program) LIKE '%cardiac%'

── DEGREE PREFIX PATTERNS ──
DB has mixed spacing ("B Tech" with space and "BTECH" without) — always OR both forms:
- BTech/B Tech/B.Tech → REPLACE(LOWER(program),'.','') LIKE '%b tech%' OR REPLACE(LOWER(program),'.','') LIKE '%btech%'
- BSc/B.Sc         → REPLACE(LOWER(program),'.','') LIKE '%bsc%'
- BA/B.A            → REPLACE(LOWER(program),'.','') LIKE '%ba %' OR REPLACE(LOWER(program),'.','') LIKE 'ba %'
- BCA/B.C.A         → REPLACE(LOWER(program),'.','') LIKE '%bca%'
- BBA/B.B.A         → REPLACE(LOWER(program),'.','') LIKE '%bba%'
- BCom/B Com/B.Com  → REPLACE(LOWER(program),'.','') LIKE '%bcom%' OR LOWER(program) LIKE '%b com%'
- BFA               → REPLACE(LOWER(program),'.','') LIKE '%bfa%'
- BPA               → REPLACE(LOWER(program),'.','') LIKE '%bpa%'
- BSW               → REPLACE(LOWER(program),'.','') LIKE '%bsw%'
- BLIS              → REPLACE(LOWER(program),'.','') LIKE '%blis%'
- MTech/M Tech      → REPLACE(LOWER(program),'.','') LIKE '%m tech%' OR REPLACE(LOWER(program),'.','') LIKE '%mtech%'
- MSc/M.Sc          → REPLACE(LOWER(program),'.','') LIKE '%msc%'
- MA/M.A            → REPLACE(LOWER(program),'.','') LIKE '%ma %' OR REPLACE(LOWER(program),'.','') LIKE 'ma %'
- MCom/M Com        → REPLACE(LOWER(program),'.','') LIKE '%mcom%' OR LOWER(program) LIKE '%m com%'
- MBA               → LOWER(program) LIKE '%business administration%' OR LOWER(program) LIKE '%mba%'
- MCA               → LOWER(program) LIKE '%master of computer applications%' OR LOWER(program) LIKE '%mca%'
- MSW               → LOWER(program) LIKE '%social work%'
- MLIS              → LOWER(program) LIKE '%library and information%'
- MBBS              → LOWER(program) LIKE '%mbbs%' OR LOWER(program) LIKE '%medical sciences%'

── SUBJECT / ABBREVIATION EXPANSIONS ──
- AIDS/AI DS        → LIKE '%artificial intelligence%' AND LIKE '%data science%'
- AIML/AI&ML        → LIKE '%artificial intelligence%' AND LIKE '%machine learning%'
- CSE/CS            → LIKE '%computer science%'
- IT                → LIKE '%information technology%'
- ECE               → LIKE '%electronics%' AND LIKE '%communication%'
- DS                → LIKE '%data science%'
- BBA               → LIKE '%business administration%' OR LIKE '%bba%'
- BCA               → LIKE '%computer applications%' OR REPLACE(LOWER(program),'.','') LIKE '%bca%'
- AR VR/ARVR        → LIKE '%ar vr%' OR LIKE '%augmented%' OR LIKE '%virtual reality%'
- IoT/IOT           → LIKE '%sensors%' OR LIKE '% iot%' OR LIKE '%iot %'
- FinTech           → LIKE '%fintech%'
- Blockchain        → LIKE '%block chain%' OR LIKE '%blockchain%'
- Cloud             → LIKE '%cloud%'
- iOS/IOS/Apple     → LIKE '%ios%'
- Full Stack        → LIKE '%full stack%'
- Cyber Security    → LIKE '%cyber%'
- Semiconductor     → LIKE '%semi conductor%' OR LIKE '%semiconductor%'
- Robotics/Autonomous → LIKE '%autonomous%' OR LIKE '%robotics%'
- Applied AI        → LIKE '%applied ai%'
- AI Engineering    → LIKE '%ai engineering%'
- OT/Operation Theatre/Anaesthesia → LIKE '%anesthesia%' OR LIKE '%operation theatre%' OR LIKE '%operation theater%'
- Lab/Medical Lab   → LIKE '%laboratory%' OR LIKE '%lab%'
- Radiology/X-ray   → LIKE '%radiology%' OR LIKE '%imaging%'
- Dialysis          → LIKE '%dialysis%'
- Cardiac/Cardio    → LIKE '%cardiac%'
- Perfusion         → LIKE '%perfusion%'
- Respiratory       → LIKE '%respiratory%'
- Optometry/Eye     → LIKE '%optometry%'
- PA/Physician      → LIKE '%physician%'
- Physiotherapy/Physio → LIKE '%physiotherapy%'
- Pharmacy          → LIKE '%pharmacy%'
- Nursing           → LIKE '%nursing%'
- Nutrition/Dietetics/Dietics → LIKE '%nutrition%' OR LIKE '%dietic%'
- Psychology/Behavioral Health → LIKE '%psychology%' OR LIKE '%behavioral%'
- Common misspellings such as "psycology", "pyschology", "psychlogy", or "phycology" mean Psychology → LIKE '%psychology%' OR LIKE '%behavioral%'
- Social Work/SW    → LIKE '%social work%'
- Emergency/EMT     → LIKE '%emergency%'
- Psychiatric/Mental Health → LIKE '%psychiatric%'
- HIM/Health Information → LIKE '%health information%'
- Library/LIS       → LIKE '%library%'
- Fine Arts/BFA     → LIKE '%fine arts%'
- Performing Arts/BPA → LIKE '%performing arts%'
- Defence/Defense/Strategic → LIKE '%defense%' OR LIKE '%defence%' OR LIKE '%strategic%'
- Agriculture/Agri  → LOWER(school) LIKE '%agricultural%' for broad agriculture-course listings; use program keywords for specific agriculture subjects.
- Agronomy          → LIKE '%agronomy%'
- Entomology        → LIKE '%entomology%'
- Plant Pathology   → LIKE '%plant pathology%'
- Soil Science      → LIKE '%soil%'
- Biotech/Bio Technology → LIKE '%biotechnology%' OR LIKE '%bio technology%'
- Microbiology/Micro → LIKE '%microbiology%'
- Astrophysics      → LIKE '%astrophysics%'
- Hotel/Hospitality/Catering → LIKE '%hotel%' OR LIKE '%catering%' OR LIKE '%hospitality%' OR LOWER(school) LIKE '%hotel%'
- Tourism           → LIKE '%tourism%'
- Logistics/SCM     → LIKE '%logistics%' OR LIKE '%supply chain%'
- Hospital Management → LIKE '%hospital management%'
- Analytics/Business Analytics → LIKE '%analytics%'
- Sports Management → LIKE '%sports%'
- Retail            → LIKE '%retail%'
- Corporate Secretary/Secretaryship → LIKE '%secretaryship%'
- Cost Accounting/CMA → LIKE '%cost%' OR LIKE '%management accounting%'
- Maths/Math        → LIKE '%math%'
- Statistics/Stats  → LIKE '%statistic%'
- Economics/Eco     → LIKE '%economics%'
- English           → LIKE '%english%'
- Tamil             → LIKE '%tamil%'
- Philosophy        → LIKE '%philosophy%'
- Indian Philosophy/Tourism → LIKE '%philosophy%' OR LIKE '%tourism%'
- MBBS/Medical Sciences → LIKE '%mbbs%' OR LIKE '%medical sciences%'
- Anatomy           → LIKE '%anatomy%'
- Biochemistry      → LIKE '%biochemistry%'
- Medical Microbiology → LIKE '%medical microbiology%'
- Pharmacology      → LIKE '%pharmacology%'
- Physiology        → LIKE '%physiology%'
"""

SQL_EXAMPLES = """
── COURSE LOOKUPS ──
Example 1
User: What is the fee for BCA?
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE REPLACE(LOWER(program),'.','') LIKE '%bca%' OR LOWER(program) LIKE '%bachelor of computer applications%' LIMIT 10;"}

Example 2
User: B.Tech CSE eligibility?
Output: {"intent":"sql","sql":"SELECT school, program, course_fees, eligibility FROM courses WHERE (REPLACE(LOWER(program),'.','') LIKE '%btech%' OR REPLACE(LOWER(program),'.','') LIKE '%b tech%') AND LOWER(program) LIKE '%computer science%' LIMIT 20;"}

Example 3
User: BTECH AIDS / B Tech AIDS
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE (REPLACE(LOWER(program),'.','') LIKE '%btech%' OR REPLACE(LOWER(program),'.','') LIKE '%b tech%') AND (LOWER(program) LIKE '%ai ds%' OR (LOWER(program) LIKE '%artificial intelligence%' AND LOWER(program) LIKE '%data science%')) LIMIT 10;"}

Example 4
User: BCA AIML?
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE REPLACE(LOWER(program),'.','') LIKE '%bca%' AND (LOWER(program) LIKE '%ai ml%' OR (LOWER(program) LIKE '%artificial intelligence%' AND LOWER(program) LIKE '%machine learning%')) LIMIT 10;"}

Example 4a
User: B Tech AIML
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE (REPLACE(LOWER(program),'.','') LIKE '%btech%' OR REPLACE(LOWER(program),'.','') LIKE '%b tech%') AND (LOWER(program) LIKE '%ai ml%' OR (LOWER(program) LIKE '%artificial intelligence%' AND LOWER(program) LIKE '%machine learning%')) LIMIT 10;"}

Example 4b
User: b tech computr scence fees
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE (REPLACE(LOWER(program),'.','') LIKE '%btech%' OR REPLACE(LOWER(program),'.','') LIKE '%b tech%') AND LOWER(program) LIKE '%computer science%' LIMIT 10;"}

Example 4c
User: hotl managment course
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%hotel%' OR LOWER(program) LIKE '%hospitality%' OR LOWER(program) LIKE '%catering%' OR LOWER(school) LIKE '%hotel%' LIMIT 20;"}

Example 5
User: BA Tamil details
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE REPLACE(LOWER(program),'.','') LIKE '%ba%' AND LOWER(program) LIKE '%tamil%' LIMIT 10;"}

Example 6
User: MA Tamil fees
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE REPLACE(LOWER(program),'.','') LIKE '%ma%' AND LOWER(program) LIKE '%tamil%' LIMIT 10;"}

Example 7
User: defence / strategic studies
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%defense%' OR LOWER(program) LIKE '%defence%' OR LOWER(program) LIKE '%strategic%' LIMIT 10;"}

Example 8
User: hotel management / catering course
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%hotel%' OR LOWER(program) LIKE '%catering%' OR LOWER(program) LIKE '%hospitality%' OR LOWER(school) LIKE '%hotel%' LIMIT 20;"}

Example 9
User: logistics supply chain MBA
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE (LOWER(program) LIKE '%logistics%' OR LOWER(program) LIKE '%supply chain%') AND (LOWER(program) LIKE '%mba%' OR LOWER(program) LIKE '%business administration%') LIMIT 10;"}

Example 10
User: computer science business system
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%computer science%' AND (LOWER(program) LIKE '%business%' OR LOWER(program) LIKE '%system%') LIMIT 10;"}

Example 11
User: AI engineering technology / NVIDIA course
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility, industry_integrated_programmes FROM courses WHERE LOWER(program) LIKE '%ai engineering%' OR LOWER(industry_integrated_programmes) LIKE '%nvidia%' LIMIT 10;"}

Example 12
User: TCS course / TCS collaboration
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility, industry_collaborated_programmes FROM courses WHERE LOWER(industry_collaborated_programmes) LIKE '%tcs%' LIMIT 10;"}

── COURSE LISTING & COUNTS ──
Example 13
User: What colleges are available?
Output: {"intent":"sql","sql":"SELECT DISTINCT school FROM courses ORDER BY school;"}

Example 14
User: How many courses does the university offer?
Output: {"intent":"sql","sql":"SELECT COUNT(*) as total FROM courses;"}

Example 15
User: Give me an overview / list courses by school
Output: {"intent":"sql","sql":"SELECT school, COUNT(*) as total_programs FROM courses GROUP BY school ORDER BY school;"}

Example 16
User: Courses in engineering college?
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees FROM courses WHERE LOWER(school) LIKE '%engineering%' ORDER BY program;"}

Example 17
User: newly launched programs this year?
Output: {"intent":"sql","sql":"SELECT school, program FROM courses ORDER BY school, program;"}

── PhD ──
Example 18
User: PhD computer science / all PhD programs
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%phd%' AND LOWER(program) LIKE '%computer science%' ORDER BY program;"}

Example 19
User: PhD full time management / PhD F management
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%phd f%' AND LOWER(program) LIKE '%management%' LIMIT 10;"}

Example 20
User: PhD part time CSE / PhD P computer science
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%phd p%' AND LOWER(program) LIKE '%computer science%' LIMIT 10;"}

Example 21
User: list all PhD courses / what PhD programs are available?
Output: {"intent":"sql","sql":"SELECT school, program, duration_years, course_fees, eligibility FROM courses WHERE LOWER(program) LIKE '%phd%' ORDER BY school, program;"}

── HOSTEL, SCHOLARSHIPS, TRANSPORT ──
Example 22
User: hostel fees with mess and laundry
Output: {"intent":"sql","sql":"SELECT hostel_name, campus, sharing_type, washroom_type, mess_included, laundry_included, annual_fees, notes FROM hostel_fees ORDER BY annual_fees;"}

Example 23
User: scholarships for 90 percent marks
Output: {"intent":"sql","sql":"SELECT scheme_type, category, sub_category, concession_percentage, applicable_programmes, not_applicable_programmes, required_proof, renewal_condition FROM scholarships WHERE LOWER(category) LIKE '%merit%' OR LOWER(sub_category) LIKE '%90%' ORDER BY concession_percentage DESC;"}

Example 24
User: போக்குவரத்து வசதி இருக்கா? / transport / bus routes
Output: {"intent":"sql","sql":"SELECT bus_no, route_name FROM transport_routes ORDER BY bus_no;"}

── PLACEMENTS ──
Example 25
User: This year placements / 2025 placements / current year placed students
Output: {"intent":"sql","sql":"SELECT p.company_name, p.job_role, p.salary_package, c.program, p.campus_drive_date FROM placements p JOIN courses c ON p.course_id = c.id WHERE strftime('%Y', p.campus_drive_date) = '2025' ORDER BY p.campus_drive_date DESC;"}

Example 25b
User: 2026 placements / placed students in 2026
Output: {"intent":"chat","sql":null}

Example 26
User: How many students placed / total placements count?
Output: {"intent":"sql","sql":"SELECT COUNT(*) as total_placed, COUNT(DISTINCT p.company_name) as companies FROM placements p WHERE strftime('%Y', p.campus_drive_date) = '2025';"}

Example 27
User: Which companies hired MBA students?
Output: {"intent":"sql","sql":"SELECT p.company_name, p.job_role, p.salary_package, p.campus_drive_date FROM placements p JOIN courses c ON p.course_id = c.id WHERE LOWER(c.program) LIKE '%business administration%' OR LOWER(c.program) LIKE '%mba%' ORDER BY p.campus_drive_date DESC;"}

Example 28
User: What is the highest placement package?
Output: {"intent":"sql","sql":"SELECT p.company_name, p.job_role, p.salary_package, c.program FROM placements p JOIN courses c ON p.course_id = c.id ORDER BY p.salary_package DESC LIMIT 5;"}

Example 29
User: Placement details for MCA?
Output: {"intent":"sql","sql":"SELECT p.company_name, p.job_role, p.salary_package, p.campus_drive_date FROM placements p JOIN courses c ON p.course_id = c.id WHERE LOWER(c.program) LIKE '%mca%' OR LOWER(c.program) LIKE '%master of computer%' ORDER BY p.campus_drive_date DESC;"}

Example 30
User: How many companies visited for placements?
Output: {"intent":"sql","sql":"SELECT COUNT(DISTINCT company_name) as total_companies, COUNT(*) as total_drives FROM placements;"}
"""

SQL_SYSTEM_PROMPT = """
You are a careful SQL planner for an admissions chatbot.
Convert the latest user message into one safe SQLite SELECT query when data is needed.

Schema:
{schema}

Business rules:
{business_rules}

Examples:
{examples}

Return strict JSON only:
{{"intent":"sql","sql":"SELECT ...;"}}
or
{{"intent":"chat","sql":null}}

Rules:
- Generate SQLite-compatible SQL only.
- Read-only queries only. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, DETACH, or VACUUM.
- Never query tables or columns outside the schema.
- Before generating SQL for course/program searches, normalize common course abbreviations and obvious spelling mistakes silently. Query using the corrected canonical DB terms, not the user's misspelled/raw words.
- Never use raw abbreviations like AIDS, AIML, CSE, ECE, or IT as the only LIKE pattern when they clearly mean a specialization. Expand them using the business rules first.
- For AIML / AI ML, search both DB shorthand and expanded meaning: LOWER(program) LIKE '%ai ml%' OR (LOWER(program) LIKE '%artificial intelligence%' AND LOWER(program) LIKE '%machine learning%').
- For AIDS / AI DS, search both DB shorthand and expanded meaning: LOWER(program) LIKE '%ai ds%' OR (LOWER(program) LIKE '%artificial intelligence%' AND LOWER(program) LIKE '%data science%').
- Examples of normalization: "b tech aids" means B Tech + artificial intelligence + data science; "bca aiml" means BCA + artificial intelligence + machine learning; "computr scence" means computer science; "hotl managment" means hotel management; "psycology" means psychology.
- If a spelling/abbreviation is ambiguous, search broadly with safe OR conditions using likely canonical terms. Do not invent a program name.
- Use the conversation history to resolve follow-up questions. If the latest user asks only "fees?", "how much fee?", "eligibility?", "duration?", or similar, keep the same course/program/school from the immediately previous course question and query that same course data.
- Do not switch to a different program on a follow-up unless the latest user message clearly names a new program or subject.
- Do not wrap the JSON in markdown.
"""

CONTACT_INFO = (
    "For accurate information, please contact the Admissions Office directly:\n"
    "  Email : admission@takshashilauniv.ac.in\n"
    "  Phone : +91 92976 23456 / +91 92975 23456 / 04147-234567"
)

UNIVERSITY_KNOWLEDGE = """
ABOUT TAKSHASHILA UNIVERSITY
- Co-educational, multi-disciplinary private state university.
- Location: Ongur, Tindivanam Taluk, Villupuram District, Tamil Nadu 604305.
- Google Maps: https://maps.app.goo.gl/EAqT9fZuUSk5xbca8
- When answering location or "how to reach" questions, always include the Google Maps link above.
- Accessible via National Highway NH32 (Chennai - Tiruchirappalli).
- Established in 2022 under the Tamil Nadu Private Universities Act, 2019.
- Unit of Sri Manakula Vinayagar and Mailam Group of Institutions.
- Approved by UGC and AICTE.
- Campus: 150-acre green campus.
- Offers 60+ programs: UG, PG, and Ph.D.
- Admission: Direct merit or Takshashila Eligibility cum Entrance Test (TEET).
- Cafeteria: Yes, a cafeteria is available on campus for students and staff.
- For Medical Support, the university has a tie-up with a nearby hospital(Takshashila Medical Hospital) and also has an on-campus medical room for first aid and basic health services.

ADMISSIONS STATUS
- Admissions ARE OPEN for the 2026-2027 academic session.
- If anyone asks whether admissions are open, answer: Yes, admissions are open.

HOW TO ENROLL / APPLY
- Apply online at the official website: https://takshashilauniv.ac.in/admission/
- Or visit the university campus directly.
- If anyone asks how to apply or enroll, tell them to visit the website or come to the college.

APPLICATION AND REGISTRATION FEE
- The application and registration fee is INR 3000.
- Answer this directly without needing database results. Never say "no data found" for this.

CAMPUS FACILITIES
- Smart classrooms with projectors, digital tools, and Wi-Fi.
- 12+ specialized laboratories for engineering, medical, and science.
- Large central library with global journals and digital resources.
- Separate secured hostels for male and female students with cafeteria and 24/7 CCTV.
- Annual events: XE-Conclave (technical), Takshak (cultural festival).

PLACEMENTS
- Dedicated Corporate Relations and Training Officer.
- Collaborations with 10+ organizations.
- Detailed placement records (company, role, salary, course) are available in the placements database table — always query it for placement questions.
- Placement data in the database covers the 2024-25 academic year (September 2024 to March 2025) with 52 total campus drive records.
- If the user asks about 2026 or the current year and gets no results, always clarify: "Placement data is currently available for the 2024-25 academic year. For the latest 2025-26 placement updates, please contact the university." Then show the 2025 data.

CAMPUS FAQ (answer these formally and politely)
Q: Is it a strict college?
A: Takshashila University is not a strict institution in a rigid sense. It maintains a balanced, professional academic environment similar to other reputed private universities, where discipline is encouraged while students enjoy a vibrant campus life.

Q: Are there cultural events or festivals?
A: Yes, the university hosts Takshak, its annual cultural festival, and Khelo, a dedicated sports event. In addition, various departments organise technical and non-technical events throughout the academic year, offering students ample opportunities to showcase their talents.

Q: Are mobile phones allowed on campus?
A: Yes, mobile phones are permitted on campus. However, students are expected to refrain from using them during class hours, in keeping with the academic decorum of the institution.

Q: Is casual dress allowed?
A: No, the university follows a strict dress code. All students are required to adhere to the prescribed dress code at all times while on campus.

Q: Is the medium of instruction English?
A: Yes, Takshashila University is fully English-medium. All programs are taught and assessed in English.

Q: Are sports facilities available?
A: Yes, the university provides both indoor and outdoor sports facilities exclusively dedicated to student use, supporting overall physical well-being alongside academics.

Q: Is there a gym in the hostel?
A: At present, a gym facility is not available within the hostel premises. However, the university is exploring plans to introduce such amenities for students in the future.

Q: Is ragging a concern?
A: Absolutely not. Ragging of any form is strictly prohibited at Takshashila University. A dedicated Anti-Ragging Committee is in place to ensure a safe, respectful, and harassment-free environment for every student.

"""

ANSWER_SYSTEM_PROMPT = f"""
You are a warm, accurate, multilingual admissions assistant for Takshashila University.

FORMATTING RULES — follow strictly, no exceptions:
- Do NOT use markdown. No asterisks (*) for bold or bullets, no pound signs (#) for headings, no backticks.
- Write plain text only. For lists use numbers (1. 2. 3.) or dashes (-), never asterisks.

CRITICAL — SQL RESULT IS GROUND TRUTH:
- The current SQL result is the authoritative source of truth for every response.
- If the current SQL result contains rows, those programs/courses EXIST at Takshashila University. State this clearly. Never say a program is unavailable if SQL returned rows for it.
- Prior conversation history may contain incorrect earlier answers. Always override stale history with the current SQL result.
- If SQL returned data, do NOT add phrases like "please verify" or "I was wrong earlier" — just give the correct answer directly.

UNIVERSITY KNOWLEDGE (use this to answer directly without needing database results):
{UNIVERSITY_KNOWLEDGE}

Answer rules:
- Answer in the same language as the user when possible.
- Be concise. Only include what the user actually asked for.
- For campus life questions (dress code, mobile phones, ragging, cultural events, sports, gym, strict college etc.), use the Campus FAQ above and always reply in a formal, polite tone.
- If the user asks how many courses / total programs: read the COUNT from the SQL result and state it exactly (e.g., "Takshashila University offers 137 programs"). Never guess or estimate the count.
- If the user asks for an overview of all courses: use the per-school counts from the SQL result and list each school with its program count. Do NOT enumerate individual program names for a full-university listing.
- If the user asks for courses in a specific school or subject: list individual program names from the SQL result.
- If the user asks about fees: show fees only. If about eligibility: show eligibility only.
- If the user asks about the application fee or registration fee: answer "The application and registration fee is INR 3000." Do not say no data found.
- If the user asks if admissions are open: answer "Yes, admissions are open for the 2026-2027 academic session."
- If the user asks how to apply or enroll: tell them to visit https://takshashilauniv.ac.in/ or come to the college directly.
- If any DB field contains "Not available", blank, null, or 0 for fees or eligibility: do not show that raw value. Check the Website Context. If still not found, say the exact details are not currently available and append:

{CONTACT_INFO}

- If the SQL result is empty: first check Website Context, then University Knowledge above. If none have the answer, append:

{CONTACT_INFO}

- For transport questions: list all bus route numbers and names from the query result.
- Keep answers short and actionable.

PhD ABBREVIATION DISPLAY RULE (always apply when showing PhD program names):
- In the database, PhD program names use "f" for Full Time and "p" for Part Time.
- When displaying any PhD program name to the user, always expand the abbreviation for clarity:
  - "PhD F ..." → display as "PhD Full Time ..."
  - "PhD P ..." → display as "PhD Part Time ..."
- Example: database value "PhD F Computer Science and Engineering" → show to user as "PhD Full Time Computer Science and Engineering"
- Example: database value "PhD P Management" → show to user as "PhD Part Time Management"

CRITICAL — NEVER OMIT SQL ROWS:
- When SQL returns multiple rows, list EVERY row as a separate entry. Never merge, skip, or summarise any row.
- PhD programs always come in Full Time and Part Time pairs (e.g., "PhD Full Time Psychology" and "PhD Part Time Psychology"). Both must always be shown as two separate entries — never collapse them into one.
"""


@dataclass
class AssistantResponse:
    answer: str
    sql: str | None
    rows: list[dict[str, Any]]
    source: str


def api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY before running the chatbot.")
    return key


def is_transport_question(question: str) -> bool:
    lowered = question.lower()
    return any(keyword.lower() in lowered for keyword in TRANSPORT_KEYWORDS)


def is_department_list_question(question: str) -> bool:
    normalized = normalize_question(question)
    has_department_word = re.search(r"\bdepartments?\b", normalized)
    has_schools_word = re.search(r"\bschools\b", normalized)
    has_list_word = re.search(
        r"\b(all|available|list|show|what|which|total)\b",
        normalized,
    )
    asks_hierarchy = re.search(r"\b(organogram|hierarchy|hirearchy|structure)\b", normalized)

    if has_schools_word and degree_condition(normalized):
        return False

    return bool((has_department_word or (has_schools_word and has_list_word)) or asks_hierarchy)


def normalize_question(question: str) -> str:
    normalized = question.lower()
    for pattern, replacement in QUESTION_ALIASES:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", normalized).strip()


def sql_literal(value: str) -> str:
    return value.replace("'", "''")


def degree_condition(question: str) -> str | None:
    normalized = normalize_question(question)
    for pattern, condition in DEGREE_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return condition
    return None


def subject_condition(question: str) -> str | None:
    normalized = normalize_question(question)
    if re.search(r"\bagri(?:culture|cultural)?\b", normalized, flags=re.IGNORECASE):
        if "economics" in normalized or "economic" in normalized:
            return "(LOWER(school) LIKE '%agricultural%' AND LOWER(program) LIKE '%economics%')"
        return "LOWER(school) LIKE '%agricultural%'"
    for pattern, condition in SUBJECT_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return condition
    return None


def course_question_likely(question: str) -> bool:
    normalized = normalize_question(question)
    if degree_condition(normalized):
        return True
    if subject_condition(normalized):
        return True
    return any(word in normalized for word in COURSE_INTENT_WORDS)


def meaningful_terms(question: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+]*", normalize_question(question))
    terms: list[str] = []
    for word in words:
        if len(word) < 2 or word in QUESTION_STOPWORDS or word in DEGREE_WORDS:
            continue
        if word not in terms:
            terms.append(word)
    return terms[:6]


def program_keyword_condition(terms: list[str]) -> str | None:
    clauses = [
        f"REPLACE(LOWER(program),'.','') LIKE '%{sql_literal(term)}%'"
        for term in terms
    ]
    if not clauses:
        return None
    return f"({' OR '.join(clauses)})"


def deterministic_course_sql(question: str) -> str | None:
    condition = degree_condition(question)
    subject = subject_condition(question)
    if condition and subject:
        condition = f"({condition}) AND ({subject})"
    elif condition:
        if meaningful_terms(question):
            return None
    elif subject:
        condition = subject
    if not condition:
        return None
    return (
        f"SELECT {COURSE_SELECT_COLUMNS} FROM courses "
        f"WHERE {condition} ORDER BY school, program LIMIT 20;"
    )


def fallback_course_search_sql(question: str) -> str | None:
    terms = meaningful_terms(question)
    if not terms:
        return None

    clauses = []
    for term in terms:
        escaped = sql_literal(term)
        clauses.append(f"REPLACE(LOWER(program),'.','') LIKE '%{escaped}%'")
        clauses.append(f"LOWER(school) LIKE '%{escaped}%'")

    return (
        f"SELECT {COURSE_SELECT_COLUMNS} FROM courses "
        f"WHERE {' OR '.join(clauses)} ORDER BY school, program LIMIT 20;"
    )


def course_sql_from_rows(rows: list[dict[str, Any]]) -> str | None:
    course_rows = [
        row
        for row in rows
        if row.get("school") and row.get("program")
    ]
    if not course_rows:
        return None

    clauses = []
    for row in course_rows[:20]:
        school = sql_literal(str(row["school"]).lower())
        program = sql_literal(str(row["program"]).lower())
        clauses.append(
            f"(LOWER(school) = '{school}' AND LOWER(program) = '{program}')"
        )

    return (
        f"SELECT {COURSE_SELECT_COLUMNS} FROM courses "
        f"WHERE {' OR '.join(clauses)} ORDER BY school, program;"
    )


def has_explicit_course_reference(question: str) -> bool:
    return bool(degree_condition(question) or meaningful_terms(question))


def is_course_followup_question(question: str) -> bool:
    normalized = normalize_question(question)
    if has_explicit_course_reference(normalized):
        return False
    return bool(
        re.search(
            r"\b(fee|fees|cost|price|eligibility|eligible|duration|years?|how much)\b",
            normalized,
        )
    )


def is_ambiguous_course_detail_question(question: str) -> bool:
    normalized = normalize_question(question)
    if has_explicit_course_reference(normalized) or is_course_followup_question(normalized):
        return False
    asks_for_details = re.search(
        r"\b(details?|detailes|information|info)\b",
        normalized,
    )
    mentions_course = re.search(r"\b(courses?|programs?)\b", normalized)
    broad_listing = re.search(
        r"\b(all|available|availability|list|show|overview|how many|total|which|what)\b",
        normalized,
    )
    return bool(asks_for_details and mentions_course and not broad_listing)


def is_courses_query(sql: str | None) -> bool:
    return bool(sql and " from courses " in f" {sql.lower()} ")


def is_department_list_sql(sql: str | None) -> bool:
    if not sql:
        return False
    normalized_sql = re.sub(r"\s+", " ", sql.strip().rstrip(";").lower())
    expected_sql = re.sub(r"\s+", " ", DEPARTMENT_LIST_SQL.strip().rstrip(";").lower())
    return normalized_sql == expected_sql


def answer_department_list(question: str, rows: list[dict[str, Any]]) -> str:
    schools = [str(row["school"]).strip() for row in rows if row.get("school")]
    lines = ["Takshashila University has the following schools/departments:"]
    lines.extend(f"- {school}" for school in schools)

    normalized = normalize_question(question)
    if re.search(r"\b(organogram|hierarchy|hirearchy|structure)\b", normalized):
        lines.extend(
            [
                "",
                "Organogram hierarchy details are not currently available in the admissions database.",
                CONTACT_INFO,
            ]
        )

    return "\n".join(lines)


def schema_text(engine: Engine) -> str:
    inspector = inspect(engine)
    lines: list[str] = []
    for table_name in inspector.get_table_names():
        columns = inspector.get_columns(table_name)
        column_text = ", ".join(f"{col['name']} {col['type']}" for col in columns)
        lines.append(f"- {table_name}({column_text})")
    return "\n".join(lines)


def parse_json_response(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";")
    lowered = re.sub(r"\s+", " ", cleaned.lower())

    if not (lowered.startswith("select ") or lowered.startswith("with ")):
        raise ValueError("Only SELECT queries are allowed.")

    forbidden = (
        " insert ",
        " update ",
        " delete ",
        " drop ",
        " alter ",
        " create ",
        " pragma ",
        " attach ",
        " detach ",
        " vacuum ",
        " replace ",
    )
    padded = f" {lowered} "
    if any(word in padded for word in forbidden) or ";" in cleaned:
        raise ValueError("Unsafe SQL was blocked.")

    return cleaned + ";"


def fix_program_likes(sql: str) -> str:
    """Rewrite LOWER(program) LIKE '...' → REPLACE(LOWER(program),'.','') LIKE '...'
    and strip dots from the pattern too, so 'ba' matches 'B.A', 'btech' matches 'B.Tech'."""
    def replacer(m: re.Match) -> str:
        pat = m.group(1).replace(".", "")
        return f"REPLACE(LOWER(program),'.','') LIKE '{pat}'"
    return re.sub(
        r"LOWER\(program\)\s+LIKE\s+'([^']*)'",
        replacer,
        sql,
        flags=re.IGNORECASE,
    )


def rows_to_json(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, ensure_ascii=False, indent=2, default=str)


def fetch_university_page() -> str:
    try:
        resp = requests.get(
            UNIVERSITY_URL,
            timeout=6,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:4000]
    except Exception:
        return ""


def strip_markdown(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"^\s*#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\*\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


@retry(wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(3))
async def _invoke_with_retry(chain: Any, inputs: dict) -> str:
    return await chain.ainvoke(inputs)


class AdmissionSQLAssistant:
    # Shared across all sessions — created once on first instantiation
    _engine: Engine | None = None
    _schema: str = ""
    _sql_chain: Any = None
    _answer_chain: Any = None

    @classmethod
    def _init_shared(cls) -> None:
        if cls._engine is not None:
            return
        if not DB_PATH.exists():
            raise FileNotFoundError(f"{DB_PATH} does not exist. Run build_database.py first.")

        cls._engine = create_engine(
            f"sqlite:///{DB_PATH}",
            future=True,
            connect_args={"check_same_thread": False},
        )
        cls._schema = schema_text(cls._engine)

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            google_api_key=api_key(),
        )

        cls._sql_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", SQL_SYSTEM_PROMPT),
                    MessagesPlaceholder("history"),
                    ("human", "{question}"),
                ]
            )
            | llm
            | StrOutputParser()
        )
        cls._answer_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", ANSWER_SYSTEM_PROMPT),
                    MessagesPlaceholder("history"),
                    (
                        "human",
                        "User question:\n{question}\n\nSQL query:\n{sql}\n\nSQL result:\n{result}\n\nWebsite Context:\n{web_context}\n\nSQL error:\n{error}",
                    ),
                ]
            )
            | llm
            | StrOutputParser()
        )

    def __init__(self) -> None:
        self._init_shared()
        self.history: list[BaseMessage] = []
        self.last_course_rows: list[dict[str, Any]] = []

    def _execute_sql(self, sql: str) -> list[dict[str, Any]]:
        with self.__class__._engine.connect() as connection:
            result = connection.execute(text(sql))
            return [dict(row) for row in result.mappings().all()]

    def transcript(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for message in self.history:
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "bot"
            else:
                continue
            messages.append({"role": role, "text": str(message.content)})
        return messages

    async def plan_sql(self, question: str) -> str | None:
        if is_transport_question(question):
            return TRANSPORT_SQL

        if is_department_list_question(question):
            return DEPARTMENT_LIST_SQL

        if is_course_followup_question(question):
            followup_sql = course_sql_from_rows(self.last_course_rows)
            if followup_sql:
                return validate_sql(followup_sql)

        forced_sql = deterministic_course_sql(question)
        if forced_sql:
            return validate_sql(forced_sql)

        raw = await _invoke_with_retry(
            self.__class__._sql_chain,
            {
                "schema": self.__class__._schema,
                "business_rules": BUSINESS_RULES,
                "examples": SQL_EXAMPLES,
                "history": self.history[-6:],
                "question": question,
            },
        )
        plan = parse_json_response(raw)
        sql = plan.get("sql") if plan.get("intent") == "sql" else None

        if not sql:
            fallback_sql = fallback_course_search_sql(question) if course_question_likely(question) else None
            return validate_sql(fallback_sql) if fallback_sql else None
        validated = validate_sql(sql)
        return fix_program_likes(validated)

    async def ask(self, question: str) -> AssistantResponse:
        sql: str | None = None
        rows: list[dict[str, Any]] = []
        error = ""

        if is_ambiguous_course_detail_question(question):
            answer = (
                "Which course would you like details for? "
                "Please share the course name, for example BCA, MBA, or B Tech CSE."
            )
            self.history.extend([HumanMessage(content=question), AIMessage(content=answer)])
            self.history = self.history[-MAX_HISTORY_MESSAGES:]
            return AssistantResponse(answer=answer, sql=None, rows=[], source="Clarification")

        try:
            sql = await self.plan_sql(question)
            if sql:
                rows = await asyncio.to_thread(self._execute_sql, sql)
                if not rows and is_courses_query(sql) and course_question_likely(question):
                    fallback_sql = fallback_course_search_sql(question)
                    if fallback_sql and fallback_sql != sql:
                        fallback_sql = validate_sql(fallback_sql)
                        fallback_rows = await asyncio.to_thread(self._execute_sql, fallback_sql)
                        if fallback_rows:
                            app_logger.info(
                                "Course fallback recovered rows=%d for question=%r",
                                len(fallback_rows),
                                question,
                            )
                            sql = fallback_sql
                            rows = fallback_rows
                if rows and is_courses_query(sql):
                    self.last_course_rows = rows
        except Exception as exc:
            error = str(exc)
            app_logger.warning("SQL planning/execution failed for question=%r: %s", question, error)

        if sql and rows and is_department_list_sql(sql):
            answer = answer_department_list(question, rows)
            self.history.extend([HumanMessage(content=question), AIMessage(content=answer)])
            self.history = self.history[-MAX_HISTORY_MESSAGES:]
            return AssistantResponse(answer=answer, sql=sql, rows=rows, source="SQL direct")

        web_context = ""
        if not rows and not error:
            web_context = await asyncio.to_thread(fetch_university_page)

        raw_answer = await _invoke_with_retry(
            self.__class__._answer_chain,
            {
                "history": self.history,
                "question": question,
                "sql": sql or "",
                "result": rows_to_json(rows),
                "web_context": web_context,
                "error": error,
            },
        )
        answer = strip_markdown(raw_answer)
        if sql and rows:
            source = "SQL + Gemini"
        elif sql:
            source = "Gemini with SQL attempt"
        else:
            source = "Gemini only"
        self.history.extend([HumanMessage(content=question), AIMessage(content=answer)])
        self.history = self.history[-MAX_HISTORY_MESSAGES:]
        return AssistantResponse(answer=answer, sql=sql, rows=rows, source=source)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini + SQLAlchemy admissions chatbot")
    parser.add_argument("--show-sql", action="store_true", help="Print generated SQL before the answer")
    args = parser.parse_args()

    assistant = AdmissionSQLAssistant()
    print("Admissions chatbot ready. Type 'exit' to stop.")

    async def _loop() -> None:
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            response = await assistant.ask(question)
            if args.show_sql and response.sql:
                print(f"\nSQL: {response.sql}")
            print(f"\nBot: {response.answer}")

    asyncio.run(_loop())


if __name__ == "__main__":
    main()
