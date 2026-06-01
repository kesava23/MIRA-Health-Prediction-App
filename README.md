# MIRA - Medical Intelligence Robotic Automation

A health prediction application that collects patient blood test data and uses **Google Gemini AI** to predict possible health conditions, risk indicators, and recommendations.

## Features

### Patient Management (CRUD)
- **Create** -- Add new patient records with personal details and blood test values
- **Read** -- View all patients in a table with search by name or email
- **Update** -- Edit patient information; AI prediction is regenerated automatically
- **Delete** -- Remove patient records with a confirmation screen

### AI Health Prediction
- Integrates with **Google Gemini 2.0 Flash** API
- Analyzes Glucose, Haemoglobin, Cholesterol, and patient Age
- Generates health assessments, risk indicators, and recommendations
- Rule-based fallback if API is unavailable

### Dashboard
- Total Patients count
- Added Today count
- AI Predictions Generated count

### Data Validation
- Email format validation
- Duplicate email prevention
- Blood test values must be greater than 0
- Date of Birth cannot be a future date

### Search
- Instant filtering by patient name or email address

### Modern UI
- Dark medical theme with professional healthcare appearance
- Sidebar navigation with medical reference ranges
- Responsive layout (desktop and laptop friendly)
- Color-coded blood test values (normal/borderline/abnormal)

### Medical Reference Ranges

| Parameter   | Normal Range  |
|-------------|---------------|
| Glucose     | 70 - 99 mg/dL |
| Haemoglobin | 12 - 17.5 g/dL |
| Cholesterol | < 200 mg/dL   |

## Tech Stack

| Layer       | Technology               |
|-------------|--------------------------|
| Frontend    | HTML, CSS, Bootstrap 5   |
| Backend     | Python / Flask           |
| Database    | SQLite                   |
| AI/ML API   | Google Gemini 2.0 Flash  |
| Libraries   | Flask, google-genai, sqlite3 |

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/health-prediction-app.git
   cd health-prediction-app
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your Gemini API key
   ```

5. **Run the application**
   ```bash
   export GEMINI_API_KEY=your_key_here
   python app.py
   ```

6. Open `http://localhost:3000` in your browser.

## How It Works

1. User enters patient details and blood test values via the form
2. Backend validates all inputs (email format, duplicates, DOB, numeric values)
3. On save, the app sends blood test values and patient age to Google Gemini AI
4. Gemini returns a health risk assessment with risk indicators and recommendations
5. All records are persisted in SQLite and can be viewed, searched, edited, or deleted

## Project Structure

```
health-prediction-app/
├── app.py                      # Flask application (routes, validation, AI)
├── patients.db                 # SQLite database (auto-created on first run)
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules
├── README.md                   # Project documentation
└── templates/
    ├── base.html               # Base layout (dark theme, sidebar, nav)
    ├── index.html              # Dashboard + patient list + search
    ├── form.html               # Add / Edit patient form
    ├── view.html               # Detailed patient view
    └── delete_confirm.html     # Delete confirmation screen
```

## Task Requirement Coverage

| Requirement           | Status |
|-----------------------|--------|
| CRUD Operations       | Done   |
| User Interface        | Done   |
| Data Validation       | Done   |
| Persistent Storage    | Done   |
| AI/ML API Integration | Done   |
| Health Prediction     | Done   |
| Search Functionality  | Done   |
| Dashboard             | Done   |
| Duplicate Prevention  | Done   |
