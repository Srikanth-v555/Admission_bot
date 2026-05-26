from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
)


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "admissions.db"
SQL_PATH = BASE_DIR / "admissions.sql"

COURSE_XLSX = BASE_DIR / "Course Report (1)_fixed.xlsx"
HOSTEL_XLSX = BASE_DIR / "hostel fees1.xlsx"
SCHOLARSHIP_XLSX = BASE_DIR / "scholarship.xlsx"
TRANSPORT_XLSX = BASE_DIR / "TRANSPORT FEES 2026 - 2027.xlsx"


metadata = MetaData()

courses = Table(
    "courses",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("school", String, nullable=False),
    Column("program", String, nullable=False),
    Column("duration_years", Float),
    Column("course_fees", Integer),
    Column("industry_collaborated_programmes", Text),
    Column("industry_integrated_programmes", Text),
    Column("eligibility", Text),
)

hostel_fees = Table(
    "hostel_fees",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("hostel_name", String, nullable=False),
    Column("campus", String),
    Column("ac_type", String),
    Column("sharing_type", String),
    Column("washroom_type", String),
    Column("mess_included", Boolean),
    Column("laundry_included", Boolean),
    Column("annual_fees", Integer),
    Column("hostel_category", String),
    Column("notes", Text),
)

scholarships = Table(
    "scholarships",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("scheme_type", String, nullable=False),
    Column("category", String),
    Column("sub_category", String),
    Column("eligibility_criteria", Text),
    Column("minimum_requirement", String),
    Column("maximum_requirement", String),
    Column("concession_percentage", Float),
    Column("applicable_programmes", Text),
    Column("not_applicable_programmes", Text),
    Column("calculation_basis", Text),
    Column("required_proof", Text),
    Column("renewal_condition", Text),
    Column("remarks", Text),
)

transport_routes = Table(
    "transport_routes",
    metadata,
    Column("bus_no", Integer, primary_key=True),
    Column("route_name", String, nullable=False),
)

admission_info = Table(
    "admission_info",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("info_key", String, unique=True, nullable=False),
    Column("amount", Integer),
    Column("currency", String, default="INR"),
    Column("description", Text),
)


def clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        replacements = {
            "\ufffd": "'",
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2013": "-",
            "\u2014": "-",
            "\u00e2\u20ac\u2122": "'",
            "\u00e2\u20ac\u02dc": "'",
            "\u00e2\u20ac\u0153": '"',
            "\u00e2\u20ac\u009d": '"',
            "\u00e2\u20ac\u015c": "-",
            "\u00e2\u20ac\u201d": "-",
            "\u00c2": "",
        }
        for bad, good in replacements.items():
            value = value.replace(bad, good)
        return " ".join(value.split())
    return value


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.map(clean_value)


def load_courses() -> list[dict[str, Any]]:
    df = clean_frame(pd.read_excel(COURSE_XLSX, sheet_name="Course Report"))
    df = df.rename(
        columns={
            "No.": "id",
            "School": "school",
            "Program": "program",
            "Duration": "duration_years",
            "Course Fees": "course_fees",
            "Industry Collaborated Programmes": "industry_collaborated_programmes",
            "Industry Integrated Programmes": "industry_integrated_programmes",
            "Eligibility": "eligibility",
        }
    )
    return df[list(courses.c.keys())].to_dict("records")


def load_hostel_fees() -> list[dict[str, Any]]:
    df = clean_frame(pd.read_excel(HOSTEL_XLSX))
    return df[list(hostel_fees.c.keys())].to_dict("records")


def load_scholarships() -> list[dict[str, Any]]:
    df = clean_frame(pd.read_excel(SCHOLARSHIP_XLSX))
    return df[list(scholarships.c.keys())].to_dict("records")


def load_transport_routes() -> list[dict[str, Any]]:
    # The transport source must use Sheet2 only: route number + route name.
    df = clean_frame(pd.read_excel(TRANSPORT_XLSX, sheet_name="Sheet2"))
    df = df.rename(columns={"Bus No": "bus_no", "Bus Route Name": "route_name"})
    df = df.dropna(subset=["bus_no", "route_name"])
    df["bus_no"] = df["bus_no"].astype(int)
    return df[list(transport_routes.c.keys())].to_dict("records")


def write_sql_dump(db_path: Path, sql_path: Path) -> None:
    connection = sqlite3.connect(db_path)
    try:
        dump = "\n".join(connection.iterdump())
    finally:
        connection.close()
    sql_path.write_text(dump + "\n", encoding="utf-8")


def main() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()

    engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
    metadata.create_all(engine)

    with engine.begin() as connection:
        connection.execute(courses.insert(), load_courses())
        connection.execute(hostel_fees.insert(), load_hostel_fees())
        connection.execute(scholarships.insert(), load_scholarships())
        connection.execute(transport_routes.insert(), load_transport_routes())
        connection.execute(
            admission_info.insert(),
            [
                {
                    "id": 1,
                    "info_key": "application_and_registration_fee",
                    "amount": 3000,
                    "currency": "INR",
                    "description": "Application and registration fee",
                }
            ],
        )

    write_sql_dump(DB_PATH, SQL_PATH)
    print(f"Created {DB_PATH.name} and {SQL_PATH.name}")


if __name__ == "__main__":
    main()
