
import re


def _collapse_spaces(value):
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.strip().split())
    return cleaned if cleaned else None


def normalize_name(value):
    cleaned = _collapse_spaces(value)
    return cleaned.title() if cleaned else None


def normalize_college(value):
    # Preserve college casing (e.g., acronyms like YCCE) while cleaning extra spaces.
    return _collapse_spaces(value)


def normalize_degree(value):
    cleaned_display = _collapse_spaces(value)
    if not cleaned_display:
        return None

    cleaned = cleaned_display.lower()

    degree_mapping = {
        "btech": "B.Tech",
        "b.tech": "B.Tech",
        "b.tech.": "B.Tech",
        "b tech": "B.Tech",
        "b. tech": "B.Tech",
        "bachelor of technology": "B.Tech",
        "mtech": "M.Tech",
        "m.tech": "M.Tech",
        "m.tech.": "M.Tech",
        "m tech": "M.Tech",
        "m. tech": "M.Tech",
        "master of technology": "M.Tech",
        "b.e": "B.E.",
        "b.e.": "B.E.",
        "be": "B.E.",
        "b e": "B.E.",
        "bachelor of engineering": "B.E.",
        "m.e": "M.E.",
        "m.e.": "M.E.",
        "me": "M.E.",
        "master of engineering": "M.E.",
        "bca": "BCA",
        "mca": "MCA",
        "bsc": "B.Sc",
        "b.sc": "B.Sc",
        "b.sc.": "B.Sc",
        "msc": "M.Sc",
        "m.sc": "M.Sc",
        "m.sc.": "M.Sc",
        "bba": "BBA",
        "mba": "MBA",
        "bcom": "B.Com",
        "b.com": "B.Com",
        "phd": "Ph.D.",
        "ph.d": "Ph.D.",
        "ph.d.": "Ph.D.",
    }

    return degree_mapping.get(cleaned, cleaned_display)


def normalize_department(value):
    cleaned_display = _collapse_spaces(value)
    if not cleaned_display:
        return None

    cleaned = cleaned_display.lower()

    department_mapping = {
        "cse ds": "CSE Data Science",
        "cse-ds": "CSE Data Science",
        "cse data science": "CSE Data Science",
        "cse (data science)": "CSE Data Science",
        "cse - data science": "CSE Data Science",
        "cse in data science": "CSE Data Science",
        "computer science and data science": "CSE Data Science",
        "computer science & data science": "CSE Data Science",
        "cse": "Computer Science and Engineering",
        "computer science and engineering": "Computer Science and Engineering",
        "computer science & engineering": "Computer Science and Engineering",
        "computer science engineering": "Computer Science and Engineering",
        "cs": "Computer Science",
        "computer science": "Computer Science",
        "it": "Information Technology",
        "information technology": "Information Technology",
        "ece": "Electronics and Communication Engineering",
        "electronics and communication": "Electronics and Communication Engineering",
        "electronics and communication engineering": "Electronics and Communication Engineering",
        "electronics & communication engineering": "Electronics and Communication Engineering",
        "ai": "Artificial Intelligence",
        "artificial intelligence": "Artificial Intelligence",
        "ai engineering": "AI Engineering",
        "ai & ds": "AI and Data Science",
        "aids": "AI and Data Science",
        "ai and ds": "AI and Data Science",
        "artificial intelligence and data science": "AI and Data Science",
        "data science": "Data Science",
        "cyber security": "Cyber Security",
        "cybersecurity": "Cyber Security",
        "mech": "Mechanical Engineering",
        "mechanical": "Mechanical Engineering",
        "mechanical engineering": "Mechanical Engineering",
        "civil": "Civil Engineering",
        "civil engineering": "Civil Engineering",
    }

    return department_mapping.get(cleaned, cleaned_display)


def normalize_academic_year(value):
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value if 1 <= value <= 4 else None

    if isinstance(value, float):
        if value.is_integer():
            year_int = int(value)
            return year_int if 1 <= year_int <= 4 else None
        return None

    cleaned = " ".join(str(value).strip().lower().split())

    year_mapping = {
        "one": 1,
        "first": 1,
        "first year": 1,
        "1st": 1,
        "1st year": 1,
        "two": 2,
        "second": 2,
        "second year": 2,
        "2nd": 2,
        "2nd year": 2,
        "three": 3,
        "third": 3,
        "third year": 3,
        "3rd": 3,
        "3rd year": 3,
        "four": 4,
        "fourth": 4,
        "fourth year": 4,
        "4th": 4,
        "4th year": 4,
    }

    if cleaned in year_mapping:
        return year_mapping[cleaned]

    match = re.fullmatch(r"(?:year\s*)?([1-4])(?:st|nd|rd|th)?(?:\s*year)?", cleaned)
    if match:
        return int(match.group(1))

    return None


def normalize_hobbies(hobbies):
    if not hobbies:
        return []

    if isinstance(hobbies, str):
        hobbies = [hobbies]

    normalized = []
    seen = set()

    for hobby in hobbies:
        cleaned = _collapse_spaces(hobby)
        if not cleaned:
            continue
        formatted = cleaned.title()
        key = formatted.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(formatted)

    return normalized


def normalize_student(student):
    data = student.model_dump() if hasattr(student, "model_dump") else dict(student)

    return {
        "name": normalize_name(data.get("name")),
        "college": normalize_college(data.get("college")),
        "degree": normalize_degree(data.get("degree")),
        "department": normalize_department(data.get("department")),
        "academic_year": normalize_academic_year(data.get("academic_year")),
        "hobbies": normalize_hobbies(data.get("hobbies")),
    }
