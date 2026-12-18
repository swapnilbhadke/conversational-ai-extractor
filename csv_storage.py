
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from normalizer import (
    normalize_academic_year,
    normalize_college,
    normalize_degree,
    normalize_department,
    normalize_hobbies,
    normalize_name,
    normalize_student,
)


DEFAULT_CSV_FILE = Path(__file__).resolve().parent / "data" / "personal_information.csv"
CSV_FILE = str(DEFAULT_CSV_FILE)

COLUMNS = [
    "student_id",
    "name",
    "college",
    "degree",
    "department",
    "academic_year",
    "hobbies",
    "created_at",
    "updated_at",
]


def current_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_hobbies_cell(value):
    """Parse a stored CSV hobbies cell into a list of hobby strings."""
    if not value or not isinstance(value, str):
        return []

    stripped = value.strip()
    if not stripped:
        return []

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, TypeError):
        pass

    return [stripped]


def normalize_hobby_cell(value):
    """Convert hobby values into a JSON array string."""
    hobbies = parse_hobbies_cell(value)
    return json.dumps(hobbies, ensure_ascii=False)


def _is_legacy_schema(columns):
    """Return True if the CSV uses legacy columns or lacks student_id."""
    col_set = set(columns)
    return "student_id" not in col_set or "year" in col_set or "hobby" in col_set


def migrate_existing_data(csv_file=CSV_FILE):
    """Load CSV records and migrate legacy schemas into the standardized schema."""
    csv_path = Path(csv_file)

    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)

    try:
        old_df = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=COLUMNS)

    if old_df.empty and len(old_df.columns) == 0:
        return pd.DataFrame(columns=COLUMNS)

    if old_df.empty:
        return pd.DataFrame(columns=COLUMNS)

    # Preserve already-standardized records without mutating existing values.
    if not _is_legacy_schema(old_df.columns):
        df = old_df.copy()
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[COLUMNS]

    migrated_records = []

    for _, row in old_df.iterrows():
        record = row.to_dict()

        old_year = record.get("academic_year", record.get("year", ""))
        old_hobby = record.get("hobbies", record.get("hobby", ""))

        created = record.get("created_at") or current_timestamp()
        norm_year = normalize_academic_year(old_year)

        migrated = {
            "student_id": record.get("student_id") or str(uuid.uuid4()),
            "name": normalize_name(record.get("name")) or "",
            "college": normalize_college(record.get("college")) or "",
            "degree": normalize_degree(record.get("degree")) or "",
            "department": normalize_department(record.get("department")) or "",
            "academic_year": str(norm_year) if norm_year is not None else "",
            "hobbies": json.dumps(
                normalize_hobbies(parse_hobbies_cell(old_hobby)),
                ensure_ascii=False,
            ),
            "created_at": created,
            "updated_at": record.get("updated_at") or created,
        }
        migrated_records.append(migrated)

    return pd.DataFrame(migrated_records, columns=COLUMNS)


def load_records(csv_file=CSV_FILE):
    """Load all student records using the standardized 9-column schema."""
    return migrate_existing_data(csv_file=csv_file)


def _format_for_csv(normalized_data):
    """Convert normalized student dictionary into CSV-ready string fields."""
    year = normalized_data.get("academic_year")
    hobbies = normalized_data.get("hobbies") or []

    return {
        "name": normalized_data.get("name") or "",
        "college": normalized_data.get("college") or "",
        "degree": normalized_data.get("degree") or "",
        "department": normalized_data.get("department") or "",
        "academic_year": str(year) if year is not None else "",
        "hobbies": json.dumps(hobbies, ensure_ascii=False),
    }


def _compute_field_changes(old_row, normalized_data):
    """Compute fields that have new non-empty values different from the existing row."""
    csv_ready = _format_for_csv(normalized_data)
    changes = {}

    for field in ["name", "college", "degree", "department", "academic_year"]:
        new_value = csv_ready[field]
        old_value = str(old_row.get(field, ""))
        if new_value and new_value != old_value:
            changes[field] = {
                "old": old_value,
                "new": new_value,
            }

    new_hobbies = normalized_data.get("hobbies") or []
    old_hobbies = parse_hobbies_cell(str(old_row.get("hobbies", "")))

    # Only update hobbies if new hobbies were explicitly extracted and differ from existing ones.
    if new_hobbies and [h.casefold() for h in new_hobbies] != [h.casefold() for h in old_hobbies]:
        changes["hobbies"] = {
            "old": json.dumps(old_hobbies, ensure_ascii=False),
            "new": json.dumps(new_hobbies, ensure_ascii=False),
        }

    return changes


def inspect_save_action(student, csv_file=CSV_FILE):
    """
    Analyze whether a student record is new, a duplicate/update, or missing an identifier.

    Does not modify the CSV file.
    """
    normalized = normalize_student(student)
    df = load_records(csv_file=csv_file)

    name = normalized.get("name")
    college = normalized.get("college")

    if not name:
        return {
            "status": "missing_identifier",
            "message": "Student name is required to save or check for duplicates.",
            "normalized": normalized,
            "df": df,
            "matches": [],
            "changes": {},
        }

    if not df.empty:
        name_mask = df["name"].astype(str).str.casefold() == name.casefold()
    else:
        name_mask = pd.Series(dtype=bool)

    if college:
        if not df.empty:
            college_mask = df["college"].astype(str).str.casefold() == college.casefold()
            matches_df = df[name_mask & college_mask]
        else:
            matches_df = df
    else:
        matches_df = df[name_mask] if not df.empty else df

    if len(matches_df) == 0:
        return {
            "status": "new",
            "message": "Ready to save as a new student record.",
            "normalized": normalized,
            "df": df,
            "matches": [],
            "changes": {},
        }

    if len(matches_df) > 1:
        matches_list = [
            {"index": int(idx), "record": row.to_dict()}
            for idx, row in matches_df.iterrows()
        ]
        return {
            "status": "multiple_matches",
            "message": f"Found {len(matches_df)} existing records matching '{name}'. Please choose how to proceed.",
            "normalized": normalized,
            "df": df,
            "matches": matches_list,
            "changes": {},
        }

    match_idx = int(matches_df.index[0])
    existing_record = df.loc[match_idx].to_dict()
    changes = _compute_field_changes(existing_record, normalized)

    if not college:
        return {
            "status": "possible_duplicate",
            "message": f"Found an existing record for '{name}' (college not provided in new input).",
            "normalized": normalized,
            "df": df,
            "matches": [{"index": match_idx, "record": existing_record}],
            "changes": changes,
        }

    if not changes:
        return {
            "status": "no_changes",
            "message": "Duplicate record detected with no new information to update.",
            "normalized": normalized,
            "df": df,
            "matches": [{"index": match_idx, "record": existing_record}],
            "changes": {},
        }

    return {
        "status": "duplicate_update",
        "message": f"Existing record found for '{name}' at '{college}'. Review changes before updating.",
        "normalized": normalized,
        "df": df,
        "matches": [{"index": match_idx, "record": existing_record}],
        "changes": changes,
    }


def _write_dataframe(df, csv_file=CSV_FILE):
    csv_path = Path(csv_file)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(csv_path, index=False)


def insert_student_record(normalized_data, csv_file=CSV_FILE):
    """Insert a new student record into the CSV file and return the saved row."""
    df = load_records(csv_file=csv_file)
    now = current_timestamp()

    new_record = {
        "student_id": str(uuid.uuid4()),
        **_format_for_csv(normalized_data),
        "created_at": now,
        "updated_at": now,
    }

    updated_df = pd.concat(
        [df, pd.DataFrame([new_record], columns=COLUMNS)],
        ignore_index=True,
    )
    _write_dataframe(updated_df, csv_file=csv_file)
    return new_record


def update_student_record(match_index, changes, csv_file=CSV_FILE):
    """Apply confirmed field changes to an existing record by row index."""
    df = load_records(csv_file=csv_file)

    if match_index not in df.index:
        raise IndexError(f"Record index {match_index} not found in CSV.")

    for field, diff in changes.items():
        new_val = diff["new"] if isinstance(diff, dict) else diff
        df.loc[match_index, field] = new_val

    df.loc[match_index, "updated_at"] = current_timestamp()
    _write_dataframe(df, csv_file=csv_file)
    return df.loc[match_index].to_dict()


def save_to_csv(student, csv_file=CSV_FILE, confirm_callback=None):
    """
    Save or update a student record safely without silently overwriting data.

    confirm_callback, if provided, receives the inspection dict and must return
    True to proceed with updating an existing record.
    """
    plan = inspect_save_action(student, csv_file=csv_file)
    status = plan["status"]

    if status == "missing_identifier":
        print(f"\n{plan['message']}")
        return False

    if status == "no_changes":
        print("\nNo new information found. Existing record remains unchanged.")
        return False

    if status == "multiple_matches":
        print(f"\n{plan['message']} Manual review is required.")
        return False

    if status in ("duplicate_update", "possible_duplicate"):
        if not plan["changes"] and status == "possible_duplicate":
            print("\nMatching record found with no new changes.")
            return False

        if confirm_callback is None:
            print("\nUpdate confirmation required. Existing record was not modified.")
            return False

        if not confirm_callback(plan):
            print("\nUpdate cancelled.")
            return False

        match_index = plan["matches"][0]["index"]
        update_student_record(match_index, plan["changes"], csv_file=csv_file)
        print("\nRecord updated successfully!")
        return True

    new_record = insert_student_record(plan["normalized"], csv_file=csv_file)
    print("\nNew student information saved successfully!")
    print("Student ID:", new_record["student_id"])
    return True
