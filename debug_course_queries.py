from __future__ import annotations

import sqlite3
from pathlib import Path

from chatbot import (
    DEPARTMENT_LIST_SQL,
    deterministic_course_sql,
    fallback_course_search_sql,
    is_department_list_question,
)


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "admissions.db"

QUESTIONS = (
    "Mtech is there",
    "M tech course",
    "BCA fees",
    "MBA admission requirements",
    "is there psycology course in phd",
    "is there Psychology course in phd",
    "PhD Psychology",
    "PhD Management",
    "department",
    "dept available",
    "deoartment",
    "What are the dept available. Give me the organogram hirearchy",
    "schools available",
)


def main() -> None:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        for question in QUESTIONS:
            sql = (
                DEPARTMENT_LIST_SQL
                if is_department_list_question(question)
                else deterministic_course_sql(question) or fallback_course_search_sql(question)
            )
            rows = connection.execute(sql).fetchall() if sql else []
            print(f"\nQ: {question}")
            print(f"Rows: {len(rows)}")
            print(f"SQL: {sql}")
            for row in rows[:5]:
                if "program" in row.keys():
                    print(f"- {row['school']} | {row['program']} | fee={row['course_fees']}")
                else:
                    print(f"- {row['school']}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
