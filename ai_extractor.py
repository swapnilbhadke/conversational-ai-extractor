
import json

import httpx
from ollama import Client, ResponseError

from csv_storage import save_to_csv
from data_validator import StudentInfo
from normalizer import normalize_academic_year, normalize_student
from voice_input import transcribe_audio


OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME = "qwen3:4b"


class OllamaServiceError(RuntimeError):
    """Raised when the local Ollama server or required model is unavailable."""


def check_ollama_status(host=OLLAMA_HOST, model_name=MODEL_NAME, timeout=3.0):
    """Check whether the local Ollama server is reachable and the target model exists."""
    endpoint = host.rstrip("/")
    try:
        response = httpx.get(f"{endpoint}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except httpx.ConnectError:
        return {
            "reachable": False,
            "model_available": False,
            "models": [],
            "error": (
                f"Cannot connect to Ollama server at {endpoint}. "
                "Please ensure Ollama is running."
            ),
        }
    except httpx.TimeoutException:
        return {
            "reachable": False,
            "model_available": False,
            "models": [],
            "error": f"Timed out connecting to Ollama server at {endpoint}.",
        }
    except Exception as error:
        return {
            "reachable": False,
            "model_available": False,
            "models": [],
            "error": f"Failed to reach Ollama server at {endpoint}: {error}",
        }

    models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    ]

    model_available = any(
        installed == model_name or installed.startswith(f"{model_name}:")
        for installed in models
    )

    if not model_available:
        return {
            "reachable": True,
            "model_available": False,
            "models": models,
            "error": (
                f"Model '{model_name}' was not found in Ollama. "
                f"Available models: {', '.join(models) if models else 'none'}."
            ),
        }

    return {
        "reachable": True,
        "model_available": True,
        "models": models,
        "error": None,
    }


def extract_information(text, model_name=MODEL_NAME, host=OLLAMA_HOST):
    """Extract structured student information from natural text using local Ollama."""
    if not text or not str(text).strip():
        raise ValueError("Input text cannot be empty.")

    system_prompt = """
You are a student information extraction system.

Extract ONLY explicitly stated information from the user's message.

Fields to return:
- name
- college
- degree
- department
- academic_year
- hobbies

Rules:
1. Never invent, guess, or assume missing information.
2. If a text field (name, college, degree, department) is not mentioned, return null.
3. Keep degree (for example: "B.Tech", "M.Tech", "B.E.", "BCA") separate from department (for example: "CSE", "CSE Data Science").
4. academic_year must be an integer from 1 to 4 (e.g., "first year" -> 1, "third year" -> 3).
5. If academic_year is not mentioned or is outside 1 to 4 (such as 0, 5, 6), return null — never clamp or round it to 4.
6. hobbies must be a list of strings (return [] if none are mentioned).
7. Return only valid JSON matching the schema. Do not include explanations.
"""

    # Relax min/max bounds on academic_year in the LLM schema so out-of-range years
    # (e.g., 5 or 6) are not clamped to 4 by grammar decoding and can be safely nulled.
    extraction_schema = StudentInfo.model_json_schema()
    year_prop = extraction_schema.get("properties", {}).get("academic_year", {})
    for variant in year_prop.get("anyOf", []):
        variant.pop("minimum", None)
        variant.pop("maximum", None)

    client = Client(host=host)

    try:
        response = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text.strip()},
            ],
            format=extraction_schema,
            think=False,
            options={"temperature": 0},
        )
    except (httpx.ConnectError, httpx.TimeoutException, OSError) as error:
        raise OllamaServiceError(
            f"Ollama server is unavailable at {host}. Please ensure Ollama is running."
        ) from error
    except ResponseError as error:
        raise OllamaServiceError(f"Ollama returned an error: {error}") from error
    except Exception as error:
        raise OllamaServiceError(f"Failed to communicate with Ollama: {error}") from error

    content = response.message.content if response and response.message else ""
    if not content:
        raise ValueError("Ollama returned an empty response.")

    try:
        raw_data = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(f"Ollama returned invalid JSON: {error}") from error

    # Coerce string years (e.g. "3rd year") and drop out-of-range years safely to None.
    if "academic_year" in raw_data and raw_data["academic_year"] is not None:
        raw_data["academic_year"] = normalize_academic_year(raw_data["academic_year"])

    return StudentInfo.model_validate(raw_data)


def _cli_confirm_update(plan):
    """Prompt the user in CLI before updating an existing record."""
    print("\n===== UPDATE PREVIEW =====")
    for field, diff in plan["changes"].items():
        print(f"\n{field.upper()}")
        print(f"Old: {diff['old']}")
        print(f"New: {diff['new']}")

    confirmation = input("\nConfirm update? (yes/no): ").strip().lower()
    return confirmation in {"yes", "y"}


if __name__ == "__main__":
    print("\n===== AI DATA EXTRACTOR =====")
    print("\nChoose input method:")
    print("1. Text input")
    print("2. Audio input")

    choice = input("\nEnter your choice (1/2): ").strip()
    user_text = ""

    if choice == "1":
        print("\nEnter the person's information.")
        print("Type END when finished.\n")

        lines = []
        while True:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)

        user_text = "\n".join(lines)

    elif choice == "2":
        audio_path = input("\nEnter audio file path: ").strip().strip('"')
        try:
            user_text = transcribe_audio(audio_path)
            print("\n===== TRANSCRIBED TEXT =====")
            print(user_text)
        except Exception as error:
            print("\nAudio transcription failed:", error)
    else:
        print("\nInvalid choice.")

    if user_text.strip():
        try:
            result = extract_information(user_text)

            print("\n===== EXTRACTED INFORMATION =====")
            print(result.model_dump_json(indent=4))

            standardized_data = normalize_student(result)

            print("\n===== STANDARDIZED DATA =====")
            for key, value in standardized_data.items():
                print(f"{key}: {value}")

            save_to_csv(result, confirm_callback=_cli_confirm_update)
            print("\nData extraction completed!")
        except Exception as error:
            print("\nData extraction failed:", error)
    else:
        print("\nNo usable information provided.")
