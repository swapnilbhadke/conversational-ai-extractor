import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from ai_extractor import (
    MODEL_NAME,
    OLLAMA_HOST,
    OllamaServiceError,
    check_ollama_status,
    extract_information,
)
from csv_storage import (
    CSV_FILE,
    insert_student_record,
    inspect_save_action,
    load_records,
    update_student_record,
)
from normalizer import normalize_student
from voice_input import SUPPORTED_AUDIO_EXTENSIONS, transcribe_audio


st.set_page_config(
    page_title="Conversational AI Data Extractor",
    page_icon="🎓",
    layout="wide",
)


def init_session_state():
    """Initialize Streamlit session state keys cleanly."""
    defaults = {
        "transcribed_text": "",
        "audio_file_key": None,
        "extracted_raw": None,
        "standardized_data": None,
        "save_feedback": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_extraction_state():
    """Reset extracted data and save feedback when input changes."""
    st.session_state["extracted_raw"] = None
    st.session_state["standardized_data"] = None
    st.session_state["save_feedback"] = None


def render_sidebar():
    """Show local service status in the sidebar without clutter."""
    with st.sidebar:
        st.header("System Status")
        st.caption(f"Endpoint: `{OLLAMA_HOST}`")
        st.caption(f"Model: `{MODEL_NAME}`")

        if st.button("Check Ollama Connection", width="stretch"):
            st.session_state["ollama_status"] = check_ollama_status()

        if "ollama_status" not in st.session_state:
            st.session_state["ollama_status"] = check_ollama_status()

        status = st.session_state["ollama_status"]
        if status["reachable"] and status["model_available"]:
            st.success("Ollama connected & model ready.")
        elif status["reachable"]:
            st.warning(status["error"])
        else:
            st.error(status["error"])

        st.divider()
        st.caption(
            "All processing runs locally using Ollama, faster-whisper, Pydantic, and Pandas."
        )


def render_audio_section():
    """Handle audio upload and lazy speech-to-text transcription."""
    allowed_types = [ext.lstrip(".") for ext in sorted(SUPPORTED_AUDIO_EXTENSIONS)]
    uploaded_file = st.file_uploader(
        "Upload an audio file (.m4a, .wav, .mp3)",
        type=allowed_types,
    )

    if uploaded_file is None:
        return ""

    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state["audio_file_key"] != file_key:
        st.session_state["audio_file_key"] = file_key
        st.session_state["transcribed_text"] = ""
        clear_extraction_state()

    st.audio(uploaded_file)

    if st.button("Transcribe Audio", type="secondary"):
        suffix = Path(uploaded_file.name).suffix.lower()
        temp_path = None
        try:
            with st.spinner("Loading Whisper (if needed) and transcribing audio..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    temp_path = Path(tmp.name)

                transcript = transcribe_audio(temp_path)
                st.session_state["transcribed_text"] = transcript
                clear_extraction_state()

                if not transcript:
                    st.warning("No speech could be detected in the uploaded audio.")
        except Exception as error:
            st.error(f"Audio transcription failed: {error}")
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    if st.session_state["transcribed_text"]:
        st.subheader("Transcription Preview")
        st.text_area(
            "Transcribed text (you can review before extracting):",
            value=st.session_state["transcribed_text"],
            height=120,
            key="transcribed_preview",
        )
        return st.session_state["transcribed_preview"]

    return ""


def render_save_section(standardized_data):
    """Show duplicate detection results and require confirmation before saving/updating."""
    st.subheader("Save to CSV Storage")
    plan = inspect_save_action(standardized_data, csv_file=CSV_FILE)
    status = plan["status"]

    if status == "missing_identifier":
        st.warning(plan["message"])
        return

    if status == "no_changes":
        st.info(plan["message"])
        return

    if status == "new":
        st.info(plan["message"])
        if st.button("Confirm & Save New Record", type="primary"):
            saved = insert_student_record(plan["normalized"], csv_file=CSV_FILE)
            st.session_state["save_feedback"] = (
                "success",
                f"Saved new record for {saved['name']} (ID: {saved['student_id']}).",
            )
            st.rerun()
        return

    if status == "duplicate_update":
        st.warning(plan["message"])
        diff_rows = [
            {"Field": field, "Old Value": diff["old"] or "(empty)", "New Value": diff["new"]}
            for field, diff in plan["changes"].items()
        ]
        st.table(pd.DataFrame(diff_rows))

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Confirm Update", type="primary", width="stretch"):
                match_index = plan["matches"][0]["index"]
                updated = update_student_record(
                    match_index, plan["changes"], csv_file=CSV_FILE
                )
                st.session_state["save_feedback"] = (
                    "success",
                    f"Updated existing record for {updated['name']} (ID: {updated['student_id']}).",
                )
                st.rerun()
        with col2:
            if st.button("Cancel Update", width="stretch"):
                clear_extraction_state()
                st.session_state["save_feedback"] = ("info", "Update cancelled.")
                st.rerun()
        return

    if status == "possible_duplicate":
        st.warning(plan["message"])
        existing = plan["matches"][0]["record"]
        st.write("Existing matching record:")
        st.json(existing)

        if plan["changes"]:
            st.write("Proposed field updates:")
            diff_rows = [
                {"Field": field, "Old Value": diff["old"] or "(empty)", "New Value": diff["new"]}
                for field, diff in plan["changes"].items()
            ]
            st.table(pd.DataFrame(diff_rows))

        col1, col2, col3 = st.columns(3)
        with col1:
            if plan["changes"] and st.button(
                "Update Existing Record", type="primary", width="stretch"
            ):
                match_index = plan["matches"][0]["index"]
                updated = update_student_record(
                    match_index, plan["changes"], csv_file=CSV_FILE
                )
                st.session_state["save_feedback"] = (
                    "success",
                    f"Updated record for {updated['name']} (ID: {updated['student_id']}).",
                )
                st.rerun()
        with col2:
            if st.button("Save as New Record", width="stretch"):
                saved = insert_student_record(plan["normalized"], csv_file=CSV_FILE)
                st.session_state["save_feedback"] = (
                    "success",
                    f"Saved new record for {saved['name']} (ID: {saved['student_id']}).",
                )
                st.rerun()
        with col3:
            if st.button("Cancel", width="stretch"):
                clear_extraction_state()
                st.session_state["save_feedback"] = ("info", "Save cancelled.")
                st.rerun()
        return

    if status == "multiple_matches":
        st.warning(plan["message"])
        match_records = [m["record"] for m in plan["matches"]]
        st.dataframe(pd.DataFrame(match_records), width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save as Separate New Record", width="stretch"):
                saved = insert_student_record(plan["normalized"], csv_file=CSV_FILE)
                st.session_state["save_feedback"] = (
                    "success",
                    f"Saved new record for {saved['name']} (ID: {saved['student_id']}).",
                )
                st.rerun()
        with col2:
            if st.button("Cancel", width="stretch"):
                clear_extraction_state()
                st.session_state["save_feedback"] = ("info", "Action cancelled.")
                st.rerun()


def main():
    init_session_state()

    st.title("Conversational AI Data Extractor")
    st.write(
        "Extract, validate, normalize, and safely store structured student information "
        "from natural text or uploaded audio using local AI."
    )

    render_sidebar()

    if st.session_state["save_feedback"]:
        level, msg = st.session_state["save_feedback"]
        if level == "success":
            st.success(msg)
        else:
            st.info(msg)

    input_mode = st.radio(
        "Choose input method:",
        options=["Text Input", "Voice Input (Audio Upload)"],
        horizontal=True,
    )

    source_text = ""
    if input_mode == "Text Input":
        source_text = st.text_area(
            "Enter student information naturally:",
            height=140,
            placeholder=(
                "Example: My name is Swapnil. I study at Pallotti College, "
                "pursuing B.Tech in CSE Data Science. I'm in third year and "
                "I enjoy playing football."
            ),
        )
    else:
        source_text = render_audio_section()

    if st.button("Extract Information", type="primary"):
        st.session_state["save_feedback"] = None
        if not source_text or not source_text.strip():
            st.warning("Please provide text or transcribe an audio file before extracting.")
        else:
            try:
                with st.spinner("Extracting structured data with local Ollama (qwen3:4b)..."):
                    extracted = extract_information(source_text)
                    standardized = normalize_student(extracted)

                st.session_state["extracted_raw"] = extracted.model_dump()
                st.session_state["standardized_data"] = standardized
            except OllamaServiceError as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Extraction failed: {error}")

    if st.session_state["extracted_raw"] and st.session_state["standardized_data"]:
        st.divider()
        col_raw, col_std = st.columns(2)

        with col_raw:
            st.subheader("Structured Extraction Results")
            st.json(st.session_state["extracted_raw"])

        with col_std:
            st.subheader("Standardized Data Preview")
            std_data = st.session_state["standardized_data"]
            preview_df = pd.DataFrame(
                [
                    {
                        "Field": key,
                        "Value": (
                            ", ".join(value)
                            if isinstance(value, list)
                            else ("" if value is None else str(value))
                        ),
                    }
                    for key, value in std_data.items()
                ]
            )
            st.table(preview_df)

        render_save_section(st.session_state["standardized_data"])

    st.divider()
    st.subheader("Saved CSV Records Preview")
    records_df = load_records(csv_file=CSV_FILE)
    if records_df.empty:
        st.info("No student records stored yet.")
    else:
        st.caption(f"Total records: {len(records_df)}")
        st.dataframe(records_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
