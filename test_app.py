import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from ai_extractor import OllamaServiceError, check_ollama_status, extract_information
from csv_storage import (
    COLUMNS,
    insert_student_record,
    inspect_save_action,
    load_records,
    save_to_csv,
)
from data_validator import StudentInfo
from normalizer import normalize_academic_year, normalize_student
from voice_input import transcribe_audio, validate_audio_file


def _mock_ollama_response(payload_dict):
    return SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(payload_dict))
    )


class TestConversationalAIDataExtractor(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_csv = Path(self.temp_dir.name) / "students.csv"

    def tearDown(self):
        self.temp_dir.cleanup()

    # 1. Complete student information through text
    @patch("ai_extractor.Client")
    def test_01_complete_student_info_text(self, mock_client_cls):
        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": "swapnil",
                "college": "Pallotti College",
                "degree": "btech",
                "department": "CSE DS",
                "academic_year": 3,
                "hobbies": ["playing football"],
            }
        )

        extracted = extract_information(
            "My name is Swapnil. I study at Pallotti College, pursuing B.Tech in CSE Data Science. "
            "I'm in third year and I enjoy playing football."
        )
        normalized = normalize_student(extracted)

        self.assertEqual(normalized["name"], "Swapnil")
        self.assertEqual(normalized["college"], "Pallotti College")
        self.assertEqual(normalized["degree"], "B.Tech")
        self.assertEqual(normalized["department"], "CSE Data Science")
        self.assertEqual(normalized["academic_year"], 3)
        self.assertEqual(normalized["hobbies"], ["Playing Football"])

        saved = save_to_csv(normalized, csv_file=self.temp_csv)
        self.assertTrue(saved)

        df = load_records(csv_file=self.temp_csv)
        self.assertEqual(len(df), 1)
        self.assertEqual(list(df.columns), COLUMNS)
        self.assertEqual(df.loc[0, "name"], "Swapnil")
        self.assertEqual(df.loc[0, "academic_year"], "3")

    # 2. Complete student information through audio (pipeline integration)
    @patch("ai_extractor.Client")
    @patch("voice_input.get_whisper_model")
    def test_02_complete_student_info_audio(self, mock_get_model, mock_client_cls):
        dummy_audio = Path(self.temp_dir.name) / "sample.wav"
        dummy_audio.write_bytes(b"RIFF0000WAVEfmt ")

        mock_whisper = mock_get_model.return_value
        mock_whisper.transcribe.return_value = (
            [
                SimpleNamespace(
                    text="My name is Ananya. I study at St. Xavier College, doing B.Sc in Computer Science, second year, and I love painting."
                )
            ],
            None,
        )

        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": "Ananya",
                "college": "St. Xavier College",
                "degree": "bsc",
                "department": "computer science",
                "academic_year": 2,
                "hobbies": ["painting"],
            }
        )

        transcript = transcribe_audio(dummy_audio)
        self.assertIn("Ananya", transcript)

        extracted = extract_information(transcript)
        normalized = normalize_student(extracted)
        self.assertEqual(normalized["name"], "Ananya")
        self.assertEqual(normalized["degree"], "B.Sc")
        self.assertEqual(normalized["department"], "Computer Science")
        self.assertEqual(normalized["academic_year"], 2)
        self.assertEqual(normalized["hobbies"], ["Painting"])

    # 3. Missing name
    @patch("ai_extractor.Client")
    def test_03_missing_name(self, mock_client_cls):
        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": None,
                "college": "ABC Institute",
                "degree": "B.Tech",
                "department": "Information Technology",
                "academic_year": 2,
                "hobbies": ["coding"],
            }
        )

        extracted = extract_information(
            "I study at ABC Institute pursuing B.Tech in IT, 2nd year, and I like coding."
        )
        normalized = normalize_student(extracted)

        self.assertIsNone(normalized["name"])
        self.assertEqual(normalized["college"], "ABC Institute")

        plan = inspect_save_action(normalized, csv_file=self.temp_csv)
        self.assertEqual(plan["status"], "missing_identifier")
        self.assertFalse(save_to_csv(normalized, csv_file=self.temp_csv))

    # 4. Missing college
    @patch("ai_extractor.Client")
    def test_04_missing_college(self, mock_client_cls):
        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": "Riya Sharma",
                "college": None,
                "degree": "MCA",
                "department": "Computer Science",
                "academic_year": 1,
                "hobbies": ["chess"],
            }
        )

        extracted = extract_information(
            "My name is Riya Sharma, pursuing MCA in Computer Science, 1st year, hobbies chess."
        )
        normalized = normalize_student(extracted)

        self.assertIsNone(normalized["college"])
        self.assertEqual(normalized["name"], "Riya Sharma")
        self.assertTrue(save_to_csv(normalized, csv_file=self.temp_csv))

        df = load_records(csv_file=self.temp_csv)
        self.assertEqual(df.loc[0, "college"], "")

    # 5. Missing academic year
    @patch("ai_extractor.Client")
    def test_05_missing_academic_year(self, mock_client_cls):
        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": "Kabir Verma",
                "college": "NIT Nagpur",
                "degree": "B.Tech",
                "department": "Mechanical Engineering",
                "academic_year": None,
                "hobbies": ["photography"],
            }
        )

        extracted = extract_information(
            "I am Kabir Verma from NIT Nagpur, B.Tech Mechanical Engineering. I like photography."
        )
        normalized = normalize_student(extracted)

        self.assertIsNone(normalized["academic_year"])
        self.assertTrue(save_to_csv(normalized, csv_file=self.temp_csv))

        df = load_records(csv_file=self.temp_csv)
        self.assertEqual(df.loc[0, "academic_year"], "")

    # 6. Multiple hobbies
    def test_06_multiple_hobbies(self):
        student = StudentInfo(
            name="Maya",
            college="City College",
            hobbies=["  playing cricket ", "reading books", "Playing Cricket", "music"],
        )
        normalized = normalize_student(student)
        self.assertEqual(
            normalized["hobbies"],
            ["Playing Cricket", "Reading Books", "Music"],
        )

    # 7. Invalid academic year
    @patch("ai_extractor.Client")
    def test_07_invalid_academic_year(self, mock_client_cls):
        with self.assertRaises(ValidationError):
            StudentInfo(name="Test", academic_year=5)

        with self.assertRaises(ValidationError):
            StudentInfo(name="Test", academic_year=True)

        self.assertIsNone(normalize_academic_year(5))
        self.assertIsNone(normalize_academic_year(0))
        self.assertIsNone(normalize_academic_year(True))

        # Extraction drops out-of-range year to None without losing other fields
        mock_client = mock_client_cls.return_value
        mock_client.chat.return_value = _mock_ollama_response(
            {
                "name": "Arjun",
                "college": "State University",
                "degree": "B.Tech",
                "department": "CSE",
                "academic_year": 6,
                "hobbies": [],
            }
        )
        extracted = extract_information(
            "My name is Arjun at State University, B.Tech CSE, 6th year."
        )
        self.assertEqual(extracted.name, "Arjun")
        self.assertIsNone(extracted.academic_year)

    # 8. Empty input
    def test_08_empty_input(self):
        with self.assertRaises(ValueError):
            extract_information("")

        with self.assertRaises(ValueError):
            extract_information("   \n\t  ")

    # 9. Duplicate record
    def test_09_duplicate_record(self):
        student = StudentInfo(
            name="Swapnil",
            college="Pallotti College",
            degree="B.Tech",
            department="CSE Data Science",
            academic_year=3,
            hobbies=["Playing Football"],
        )
        self.assertTrue(save_to_csv(student, csv_file=self.temp_csv))
        # Exact duplicate should not insert or modify
        self.assertFalse(save_to_csv(student, csv_file=self.temp_csv))

        df = load_records(csv_file=self.temp_csv)
        self.assertEqual(len(df), 1)

    # 10. Updating an existing record
    def test_10_updating_existing_record(self):
        original = StudentInfo(
            name="Swapnil",
            college="Pallotti College",
            degree="B.Tech",
            department="CSE Data Science",
            academic_year=2,
            hobbies=["Playing Football"],
        )
        self.assertTrue(save_to_csv(original, csv_file=self.temp_csv))

        # Update year to 3, leave hobbies empty -> existing hobbies must NOT be wiped!
        updated = StudentInfo(
            name="Swapnil",
            college="Pallotti College",
            academic_year=3,
            hobbies=[],
        )

        # Without confirmation -> rejected
        self.assertFalse(save_to_csv(updated, csv_file=self.temp_csv))
        df_before = load_records(csv_file=self.temp_csv)
        self.assertEqual(df_before.loc[0, "academic_year"], "2")

        # User rejects confirmation -> unchanged
        self.assertFalse(
            save_to_csv(updated, csv_file=self.temp_csv, confirm_callback=lambda _p: False)
        )

        # User confirms update -> updates year, keeps degree/department/hobbies intact
        self.assertTrue(
            save_to_csv(updated, csv_file=self.temp_csv, confirm_callback=lambda _p: True)
        )
        df_after = load_records(csv_file=self.temp_csv)
        self.assertEqual(len(df_after), 1)
        self.assertEqual(df_after.loc[0, "academic_year"], "3")
        self.assertEqual(df_after.loc[0, "degree"], "B.Tech")
        self.assertEqual(json.loads(df_after.loc[0, "hobbies"]), ["Playing Football"])

    # 11. CSV file missing or empty
    def test_11_missing_or_empty_csv(self):
        missing_csv = Path(self.temp_dir.name) / "nested" / "missing.csv"
        df_missing = load_records(csv_file=missing_csv)
        self.assertTrue(df_missing.empty)
        self.assertEqual(list(df_missing.columns), COLUMNS)

        empty_csv = Path(self.temp_dir.name) / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        df_empty = load_records(csv_file=empty_csv)
        self.assertTrue(df_empty.empty)
        self.assertEqual(list(df_empty.columns), COLUMNS)

        record = insert_student_record(
            {
                "name": "Neha",
                "college": "Modern College",
                "degree": "BCA",
                "department": "Computer Science",
                "academic_year": 1,
                "hobbies": ["Sketching"],
            },
            csv_file=missing_csv,
        )
        self.assertTrue(missing_csv.exists())
        self.assertTrue(record["student_id"])

    # 12. Ollama server unavailable
    def test_12_ollama_server_unavailable(self):
        dead_endpoint = "http://127.0.0.1:19999"
        status = check_ollama_status(host=dead_endpoint, timeout=1.0)
        self.assertFalse(status["reachable"])
        self.assertFalse(status["model_available"])
        self.assertIn("Cannot connect to Ollama server", status["error"])

        with self.assertRaises(OllamaServiceError):
            extract_information("My name is Raj.", host=dead_endpoint)

    # 13. Unsupported or invalid audio file
    def test_13_unsupported_or_invalid_audio(self):
        with self.assertRaises(FileNotFoundError):
            validate_audio_file(Path(self.temp_dir.name) / "does_not_exist.wav")

        txt_file = Path(self.temp_dir.name) / "notes.txt"
        txt_file.write_text("hello", encoding="utf-8")
        with self.assertRaises(ValueError):
            transcribe_audio(txt_file)

        empty_wav = Path(self.temp_dir.name) / "empty.wav"
        empty_wav.write_bytes(b"")
        with self.assertRaises(ValueError):
            transcribe_audio(empty_wav)

        corrupt_m4a = Path(self.temp_dir.name) / "corrupt.m4a"
        corrupt_m4a.write_bytes(b"not-a-valid-audio-stream-1234567890")
        with self.assertRaises(RuntimeError):
            transcribe_audio(corrupt_m4a)


if __name__ == "__main__":
    unittest.main(verbosity=2)
