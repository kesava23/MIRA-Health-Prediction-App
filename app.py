"""
MIRA - Medical Intelligence Robotic Automation
Health Prediction Application with Google Gemini AI integration.
Flask backend with SQLite persistent storage.
"""

import os
import sqlite3
import re
from datetime import date, datetime
from flask import Flask, render_template, request, redirect, url_for, flash

# AI Integration
from google import genai

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

DATABASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patients.db")

# ---------------------------------------------------------------------------
# Gemini AI Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")


def get_gemini_client():
    """Return a configured Gemini client, or None if no key is set."""
    if GEMINI_API_KEY:
        return genai.Client(api_key=GEMINI_API_KEY)
    return None


gemini_client = get_gemini_client()

# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def get_db():
    """Return a database connection with row factory."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the patients table if it does not exist."""
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            date_of_birth TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            glucose REAL NOT NULL,
            haemoglobin REAL NOT NULL,
            cholesterol REAL NOT NULL,
            remarks TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def calculate_age(dob_str):
    """Calculate age in years from a date-of-birth string (YYYY-MM-DD)."""
    dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
    today = date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    return age


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


def validate_patient_data(data, exclude_patient_id=None):
    """Validate patient form data. Returns a list of error messages."""
    errors = []

    # Full name
    name = data.get("full_name", "").strip()
    if not name:
        errors.append("Full Name is required.")

    # Email
    email = data.get("email", "").strip()
    if not email:
        errors.append("Email Address is required.")
    elif not EMAIL_REGEX.match(email):
        errors.append("Please enter a valid email address.")
    else:
        # Duplicate email check
        conn = get_db()
        if exclude_patient_id:
            existing = conn.execute(
                "SELECT id FROM patients WHERE email = ? AND id != ?",
                (email, exclude_patient_id),
            ).fetchone()
        else:
            existing = conn.execute(
                "SELECT id FROM patients WHERE email = ?", (email,)
            ).fetchone()
        conn.close()
        if existing:
            errors.append("A patient with this email address already exists.")

    # Date of birth
    dob_str = data.get("date_of_birth", "").strip()
    if not dob_str:
        errors.append("Date of Birth is required.")
    else:
        try:
            dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
            if dob > date.today():
                errors.append("Date of Birth cannot be a future date.")
        except ValueError:
            errors.append("Date of Birth must be in YYYY-MM-DD format.")

    # Numeric blood test values — must be > 0
    for field_name, label in [
        ("glucose", "Glucose"),
        ("haemoglobin", "Haemoglobin"),
        ("cholesterol", "Cholesterol"),
    ]:
        value = data.get(field_name, "").strip()
        if not value:
            errors.append(f"{label} is required.")
        else:
            try:
                num = float(value)
                if num <= 0:
                    errors.append(f"{label} must be greater than 0.")
            except ValueError:
                errors.append(f"{label} must be a valid number.")

    return errors


# ---------------------------------------------------------------------------
# AI Prediction
# ---------------------------------------------------------------------------


def predict_health(glucose, haemoglobin, cholesterol, age):
    """
    Use Google Gemini to predict possible health conditions based on
    blood test values and patient age. Falls back to rule-based analysis
    if the API is unavailable.
    """
    if gemini_client:
        try:
            prompt = (
                f"You are a medical AI assistant. Based on the following patient "
                f"blood test results and age, provide a health risk assessment.\n\n"
                f"Patient Age: {age} years\n"
                f"- Glucose: {glucose} mg/dL (normal fasting: 70-99 mg/dL)\n"
                f"- Haemoglobin: {haemoglobin} g/dL (normal: 12-17.5 g/dL)\n"
                f"- Cholesterol: {cholesterol} mg/dL (desirable: <200 mg/dL)\n\n"
                f"Provide exactly 3 parts in plain text (no markdown):\n"
                f"1. Health Assessment: A 1-2 sentence overall assessment.\n"
                f"2. Risk Indicators: List any risk factors identified.\n"
                f"3. Recommendations: Practical health recommendations.\n\n"
                f"Keep the total response under 150 words. Be concise and clinical."
            )
            response = gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            print(f"Gemini API error: {e}")
            return _rule_based_prediction(glucose, haemoglobin, cholesterol, age)
    else:
        return _rule_based_prediction(glucose, haemoglobin, cholesterol, age)


def _rule_based_prediction(glucose, haemoglobin, cholesterol, age):
    """Fallback rule-based health prediction using standard reference ranges."""
    findings = []
    risks = []
    recommendations = []

    # Glucose assessment (normal fasting: 70-99 mg/dL)
    if glucose < 70:
        findings.append("Low glucose detected")
        risks.append("Hypoglycemia risk")
        recommendations.append("Monitor blood sugar levels regularly")
    elif glucose <= 99:
        findings.append("Normal glucose levels")
    elif glucose <= 125:
        findings.append("Elevated glucose levels")
        risks.append("Pre-diabetes risk")
        recommendations.append("Reduce sugar intake and increase physical activity")
    else:
        findings.append("High glucose levels")
        risks.append("Diabetes risk")
        recommendations.append("Consult an endocrinologist for further evaluation")

    # Haemoglobin assessment (normal: 12-17.5 g/dL)
    if haemoglobin < 12:
        findings.append("Low haemoglobin detected")
        risks.append("Anaemia risk")
        recommendations.append("Increase iron-rich foods in diet")
    elif haemoglobin <= 17.5:
        findings.append("Normal haemoglobin levels")
    else:
        findings.append("High haemoglobin detected")
        risks.append("Polycythaemia risk")
        recommendations.append("Stay hydrated and consult a haematologist")

    # Cholesterol assessment (desirable: <200 mg/dL)
    if cholesterol < 200:
        findings.append("Normal cholesterol levels")
    elif cholesterol <= 239:
        findings.append("Borderline high cholesterol")
        risks.append("Cardiovascular risk")
        recommendations.append("Regular exercise and dietary modifications recommended")
    else:
        findings.append("High cholesterol levels")
        risks.append("Elevated cardiovascular risk")
        recommendations.append("Consider medical consultation for cholesterol management")

    # Age factor
    if age > 50:
        risks.append("Age-related health screening recommended")
        recommendations.append("Schedule regular comprehensive health check-ups")

    result = "Health Assessment: " + ". ".join(findings) + ".\n"
    if risks:
        result += "Risk Indicators: " + ", ".join(risks) + ".\n"
    else:
        result += "Risk Indicators: No significant risk factors identified.\n"
    if recommendations:
        result += "Recommendations: " + ". ".join(recommendations) + "."
    else:
        result += "Recommendations: Maintain current healthy lifestyle."

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def dashboard():
    """Dashboard with stats and patient list."""
    search_query = request.args.get("search", "").strip()
    conn = get_db()

    # Dashboard statistics
    total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    today_str = date.today().strftime("%Y-%m-%d")
    added_today = conn.execute(
        "SELECT COUNT(*) FROM patients WHERE DATE(created_at) = ?", (today_str,)
    ).fetchone()[0]
    ai_predictions = conn.execute(
        "SELECT COUNT(*) FROM patients WHERE remarks != '' AND remarks IS NOT NULL"
    ).fetchone()[0]

    # Search or list all
    if search_query:
        patients = conn.execute(
            """SELECT * FROM patients
               WHERE full_name LIKE ? OR email LIKE ?
               ORDER BY created_at DESC""",
            (f"%{search_query}%", f"%{search_query}%"),
        ).fetchall()
    else:
        patients = conn.execute(
            "SELECT * FROM patients ORDER BY created_at DESC"
        ).fetchall()

    conn.close()
    return render_template(
        "index.html",
        patients=patients,
        total_patients=total_patients,
        added_today=added_today,
        ai_predictions=ai_predictions,
        search_query=search_query,
    )


@app.route("/add", methods=["GET", "POST"])
def add_patient():
    """Add a new patient record."""
    if request.method == "POST":
        data = request.form
        errors = validate_patient_data(data)

        if errors:
            for error in errors:
                flash(error, "danger")
            return render_template("form.html", patient=data, action="Add")

        glucose = float(data["glucose"])
        haemoglobin = float(data["haemoglobin"])
        cholesterol = float(data["cholesterol"])
        age = calculate_age(data["date_of_birth"].strip())

        # Get AI prediction
        remarks = predict_health(glucose, haemoglobin, cholesterol, age)

        conn = get_db()
        conn.execute(
            """INSERT INTO patients (full_name, date_of_birth, email, glucose,
               haemoglobin, cholesterol, remarks)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                data["full_name"].strip(),
                data["date_of_birth"].strip(),
                data["email"].strip(),
                glucose,
                haemoglobin,
                cholesterol,
                remarks,
            ),
        )
        conn.commit()
        conn.close()
        flash("Patient record added successfully with AI prediction.", "success")
        return redirect(url_for("dashboard"))

    return render_template("form.html", patient={}, action="Add")


@app.route("/edit/<int:patient_id>", methods=["GET", "POST"])
def edit_patient(patient_id):
    """Edit an existing patient record."""
    conn = get_db()

    if request.method == "POST":
        data = request.form
        errors = validate_patient_data(data, exclude_patient_id=patient_id)

        if errors:
            for error in errors:
                flash(error, "danger")
            return render_template(
                "form.html", patient=data, action="Edit", patient_id=patient_id
            )

        glucose = float(data["glucose"])
        haemoglobin = float(data["haemoglobin"])
        cholesterol = float(data["cholesterol"])
        age = calculate_age(data["date_of_birth"].strip())

        # Re-generate AI prediction on update
        remarks = predict_health(glucose, haemoglobin, cholesterol, age)

        conn.execute(
            """UPDATE patients SET full_name=?, date_of_birth=?, email=?,
               glucose=?, haemoglobin=?, cholesterol=?, remarks=?
               WHERE id=?""",
            (
                data["full_name"].strip(),
                data["date_of_birth"].strip(),
                data["email"].strip(),
                glucose,
                haemoglobin,
                cholesterol,
                remarks,
                patient_id,
            ),
        )
        conn.commit()
        conn.close()
        flash("Patient record updated. AI prediction regenerated.", "success")
        return redirect(url_for("dashboard"))

    patient = conn.execute(
        "SELECT * FROM patients WHERE id = ?", (patient_id,)
    ).fetchone()
    conn.close()

    if patient is None:
        flash("Patient not found.", "danger")
        return redirect(url_for("dashboard"))

    return render_template(
        "form.html", patient=patient, action="Edit", patient_id=patient_id
    )


@app.route("/delete/<int:patient_id>", methods=["GET", "POST"])
def delete_patient(patient_id):
    """Delete confirmation and deletion of a patient record."""
    conn = get_db()
    patient = conn.execute(
        "SELECT * FROM patients WHERE id = ?", (patient_id,)
    ).fetchone()

    if patient is None:
        conn.close()
        flash("Patient not found.", "danger")
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
        conn.commit()
        conn.close()
        flash("Patient record deleted successfully.", "success")
        return redirect(url_for("dashboard"))

    conn.close()
    return render_template("delete_confirm.html", patient=patient)


@app.route("/view/<int:patient_id>")
def view_patient(patient_id):
    """View a single patient record with full details."""
    conn = get_db()
    patient = conn.execute(
        "SELECT * FROM patients WHERE id = ?", (patient_id,)
    ).fetchone()
    conn.close()

    if patient is None:
        flash("Patient not found.", "danger")
        return redirect(url_for("dashboard"))

    age = calculate_age(patient["date_of_birth"])
    return render_template("view.html", patient=patient, age=age)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=3000)
