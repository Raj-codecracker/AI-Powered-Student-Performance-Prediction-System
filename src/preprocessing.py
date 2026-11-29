"""CSV loading and schema normalization for the student performance app."""

from __future__ import annotations

import csv
from io import BytesIO
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"


def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read comma- or semicolon-separated student files without pandas delimiter inference."""
    text = content.decode("utf-8-sig", errors="strict")
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    rows = list(csv.reader(StringIO(text), delimiter=delimiter, quotechar='"', strict=False))
    rows = [row for row in rows if any(value.strip() for value in row)]
    if not rows or len(rows[0]) < 6:
        raise ValueError("The CSV needs a header and at least six columns.")
    headers = [value.strip() for value in rows[0]]
    malformed = next((number for number, row in enumerate(rows[1:], start=2) if len(row) != len(headers)), None)
    if malformed is not None:
        raise ValueError(f"CSV row {malformed} has {len(rows[malformed - 1])} fields; expected {len(headers)}.")
    return pd.DataFrame(rows[1:], columns=headers)


def _read_zip(content: bytes, depth: int = 0) -> list[tuple[str, pd.DataFrame]]:
    """Read CSVs from a ZIP, including the nested ZIP layout in the supplied archive."""
    if depth > 2:
        raise ValueError("The ZIP contains too many nested archive levels.")
    found: list[tuple[str, pd.DataFrame]] = []
    with ZipFile(BytesIO(content)) as archive:
        for member in archive.infolist():
            if member.is_dir() or member.file_size > 25_000_000:
                continue
            lower_name = member.filename.lower()
            if lower_name.endswith(".csv"):
                found.append((Path(member.filename).name, _read_csv_bytes(archive.read(member))))
            elif lower_name.endswith(".zip"):
                found.extend(_read_zip(archive.read(member), depth + 1))
    return found


def _infer_subject(filename: str, frame: pd.DataFrame) -> str:
    lower = filename.lower()
    if "mat" in lower or "math" in lower:
        return "Mathematics"
    if "por" in lower or "portuguese" in lower:
        return "Portuguese"
    for col in frame.columns:
        if str(col).strip().lower() == "subject":
            return ""
    return "All subjects"


def load_frames(uploads=None) -> list[tuple[str, pd.DataFrame]]:
    """Load uploaded CSV/ZIP data, or the included UCI sample datasets."""
    frames: list[tuple[str, pd.DataFrame]] = []
    if uploads:
        if not isinstance(uploads, (list, tuple)):
            uploads = [uploads]
        for uploaded in uploads:
            name = getattr(uploaded, "name", "students.csv")
            content = uploaded.getvalue()
            if name.lower().endswith(".zip"):
                try:
                    frames.extend(_read_zip(content))
                except Exception as exc:
                    raise ValueError(f"Could not read {name}: {exc}") from exc
            elif name.lower().endswith(".csv"):
                try:
                    frames.append((name, _read_csv_bytes(content)))
                except Exception as exc:
                    raise ValueError(f"Could not read {name}: {exc}") from exc
    else:
        for filename in ("student-mat.csv", "student-por.csv"):
            path = DATASET_DIR / filename
            if path.exists():
                try:
                    # These bundled files are the original semicolon-separated UCI files.
                    frames.append((filename, pd.read_csv(path, sep=";", engine="python", encoding="utf-8-sig")))
                except Exception as exc:
                    raise ValueError(f"Could not read bundled dataset {filename}: {exc}") from exc
    if not frames:
        raise ValueError("No CSV files found. Upload one or more CSV files, or a ZIP containing CSV files.")
    return frames


def normalize_frames(frames: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame, str, list[str]]:
    """Normalize UCI Student Performance or the app's simple six-column schema."""
    normalized: list[pd.DataFrame] = []
    schema_kinds: set[str] = set()
    notes: list[str] = []

    for filename, original in frames:
        frame = original.copy()
        frame.columns = [str(column).strip() for column in frame.columns]
        by_lower = {str(column).strip().lower(): column for column in frame.columns}
        if "subject" in by_lower:
            frame = frame.rename(columns={by_lower["subject"]: "subject"})
            by_lower = {str(column).strip().lower(): column for column in frame.columns}

        if {"g1", "g2", "g3"}.issubset(by_lower):
            schema_kinds.add("uci")
            rename = {by_lower[key]: key for key in ("g1", "g2", "g3")}
            for key in ("studytime", "absences", "failures", "age", "school"):
                if key in by_lower:
                    rename[by_lower[key]] = key
            frame = frame.rename(columns=rename)
            subject = _infer_subject(filename, frame)
            if subject == "" and "subject" in frame:
                frame["subject"] = frame["subject"].astype(str)
            else:
                frame["subject"] = subject
            required = ["g1", "g2", "g3", "studytime", "absences", "failures"]
            missing = [column for column in required if column not in frame]
            if missing:
                raise ValueError(f"{filename} is missing required UCI columns: {', '.join(missing)}")
            if "age" not in frame:
                frame["age"] = 17
            if "school" not in frame:
                frame["school"] = "Unknown"
            for column in ["g1", "g2", "g3", "studytime", "absences", "failures", "age"]:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame["subject"] = frame["subject"].fillna("Unknown").astype(str)
            frame["school"] = frame["school"].fillna("Unknown").astype(str)
            frame = frame.rename(columns={"g1": "previous_mark", "g2": "second_period_mark", "g3": "final_mark"})
            frame["attendance_pct"] = (100 - frame["absences"].clip(0, 200) / 2).clip(0, 100)
            frame["study_hours"] = frame["studytime"].map({1: 1.0, 2: 3.5, 3: 7.5, 4: 12.0})
            frame["score_scale"] = 20
            frame["source_file"] = filename
            normalized.append(frame)
            continue

        required_names = {
            "previous marks": "previous_mark",
            "attendance (%)": "attendance_pct",
            "study hours/week": "study_hours",
            "assignments (%)": "assignments_pct",
            "sleep hours": "sleep_hours",
            "final marks": "final_mark",
        }
        if all(column in by_lower for column in required_names):
            schema_kinds.add("simple")
            rename = {by_lower[source]: target for source, target in required_names.items()}
            if "subject" in by_lower:
                rename[by_lower["subject"]] = "subject"
            frame = frame.rename(columns=rename)
            for column in required_names.values():
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if "subject" not in frame:
                frame["subject"] = _infer_subject(filename, frame)
            frame["score_scale"] = 100
            frame["source_file"] = filename
            normalized.append(frame)
            continue

        raise ValueError(
            f"Could not recognize the columns in {filename}. Upload the UCI student-mat.csv/student-por.csv format "
            "(G1, G2, G3, studytime, absences, failures) or the six-column template described in the README."
        )

    if len(schema_kinds) != 1:
        raise ValueError("Upload datasets that use the same column format in one batch.")
    data = pd.concat(normalized, ignore_index=True, sort=False)
    schema = next(iter(schema_kinds))
    target_scale = 20 if schema == "uci" else 100
    needed = (
        ["previous_mark", "second_period_mark", "studytime", "absences", "failures", "final_mark"]
        if schema == "uci"
        else ["previous_mark", "attendance_pct", "study_hours", "assignments_pct", "sleep_hours", "final_mark"]
    )
    before = len(data)
    data = data.dropna(subset=needed)
    if len(data) < before:
        notes.append(f"Removed {before - len(data)} rows with missing previous or final marks.")
    data = data[data["final_mark"].between(0, target_scale)]
    data["previous_mark"] = data["previous_mark"].clip(0, target_scale)
    if len(data) < 10:
        raise ValueError("At least 10 valid student records are needed to train and compare models.")
    if "subject" not in data:
        data["subject"] = "All subjects"
    data["risk"] = data["final_mark"].map(lambda mark: risk_band(mark, target_scale))
    if "uci" in schema_kinds:
        notes.append("Attendance is estimated from absences assuming 200 school days per year; the supplied dataset does not record an attendance percentage.")
    return data.reset_index(drop=True), schema, notes


def risk_band(mark: float, scale: int) -> str:
    if scale == 20:
        return "High risk" if mark < 10 else "Needs attention" if mark < 12 else "On track"
    return "High risk" if mark < 40 else "Needs attention" if mark < 60 else "On track"

