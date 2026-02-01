# AI Music Recommender

## About

**AI Music Recommender** is a web application that helps users discover new music based on their listening preferences and track characteristics. It addresses the common problem of music discovery by combining **content-based filtering** (audio features such as danceability, energy, valence) with **user-based recommendations** (ratings and listening history), and integrates with YouTube so users can listen to recommended tracks directly.

This project was developed as a **Senior Capstone / Graduation Project** by a team of four students, demonstrating full-stack development, machine learning, and API integration skills.

---

## Key Features

- **User accounts** — Register, login, and manage a personal profile.
- **Music catalog** — Browse and search tracks from a Spotify-style dataset (genre, artist, track name).
- **AI-powered recommendations** — Get song suggestions using:
  - **Track-based similarity** (cosine similarity on audio features).
  - **User-based recommendations** (personalized suggestions from your ratings and history).
- **Ratings & listening history** — Rate tracks (1–5) and keep a history of what you’ve listened to for better recommendations.
- **Listen on YouTube** — Play recommended tracks via embedded YouTube search.
- **Chatbot** — Interactive assistant (e.g. mood-based or FAQ) powered by NLP (Hugging Face Transformers).
- **Responsive UI** — Bootstrap-based interface with light/dark theme support.

---

## Tech Stack

| Layer        | Technologies |
|-------------|--------------|
| **Backend** | Python 3, Flask, Flask-Login, Flask-SQLAlchemy |
| **Database**| SQLite |
| **ML / AI** | scikit-learn (cosine similarity, K-Nearest Neighbors), Hugging Face Transformers |
| **Data**    | pandas, NumPy |
| **APIs**    | YouTube Data API v3 (Google) |
| **Frontend**| Jinja2 templates, Bootstrap 5, Font Awesome, custom CSS (Montserrat) |
| **Environment** | python-dotenv (`.env` for API keys and secrets) |

---

## Getting Started

### Prerequisites

- **Python 3.8+**
- A **YouTube Data API v3** key (optional but required for “Listen on YouTube”). Create one in the [Google Cloud Console](https://console.cloud.google.com/).

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai_music_recommender.git
cd ai_music_recommender
```

### 2. Navigate to the application folder

The main application code lives in the `müzik-öneri` directory:

```bash
cd müzik-öneri
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`  
- **Windows (CMD):** `venv\Scripts\activate.bat`  
- **macOS/Linux:** `source venv/bin/activate`

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the `müzik-öneri` folder (this file is gitignored and must not be committed):

```env
YOUTUBE_API_KEY=your_youtube_api_key_here
SECRET_KEY=your_flask_secret_key_optional
```

Replace `your_youtube_api_key_here` with your YouTube Data API v3 key. If you omit it, the app will run but the “Listen on YouTube” feature will not work.

### 6. Initialize the database and run the app

From the `müzik-öneri` directory:

```bash
# Optional: initialize DB (Flask may create it on first run)
python -c "from app import app, db; app.app_context().push(); db.create_all(); print('DB ready')"

# Run the development server
python app.py
```

Or, if the app is configured to use `flask run`:

```bash
flask run
```

Open **http://127.0.0.1:5000** (or the URL shown in the terminal) in your browser.

### 7. (Optional) Seed the catalog

If the project provides a script or instructions to load `spotify_songs.csv` into the database, run that so the recommendation engine has tracks to work with. Otherwise, the app may start with an empty catalog until data is imported.

---

## The Team

This project was developed by a **team of four developers** as part of their university graduation requirements. It showcases collaboration on backend logic, machine learning pipelines, frontend design, and third-party API integration.

---

## License

This project is for educational purposes as a capstone/graduation project. Use and modification should respect your institution’s academic integrity policies.
