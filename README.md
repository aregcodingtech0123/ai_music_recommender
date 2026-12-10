# AI Music Recommender

**A Flask web application that recommends music from Spotify audio features and user ratings, and suggests songs for a mood you describe in text.**

![mainpage_dark](https://github.com/user-attachments/assets/32dafbf6-f7e6-4479-a237-d91293b72d96)

> University Senior Capstone / Graduation Project, developed by a team of four students.

---

## Table of Contents

1. [About the Project](#about-the-project)
2. [Key Features](#key-features)
3. [How It Works](#how-it-works)
4. [Recommendation Algorithms](#recommendation-algorithms)
5. [Emotion-Based Music Chatbot](#emotion-based-music-chatbot)
6. [Dataset](#dataset)
7. [Database Design](#database-design)
8. [Tech Stack](#tech-stack)
9. [Project Structure](#project-structure)
10. [Getting Started](#getting-started)
11. [Known Limitations](#known-limitations)
12. [Team](#team)
13. [License](#license)

---

## About the Project

Large music catalogs make discovery hard: there are far more songs than anyone can browse. **AI Music Recommender** addresses this with a catalog of roughly 26,000 tracks described by Spotify-style audio features (danceability, energy, valence, tempo, and others).

The application combines three ideas:

- **Audio-feature similarity.** Each track is a vector of 12 numeric audio features. Tracks whose vectors point in a similar direction (cosine similarity) are suggested as "similar songs".
- **Your own ratings.** When you rate tracks from 1 to 5, the app builds a taste profile from the audio features of what you rated, and ranks the tracks you have not rated against that profile.
- **Emotion classification.** A chatbot reads a sentence describing how you feel, classifies the emotion with a Hugging Face Transformers model, and returns songs whose audio features fit that emotion.

Playback is delegated to YouTube: the app finds a matching video through the YouTube Data API and links to it.

The project was built as a university graduation project by a team of four students. It demonstrates full-stack development, a data pipeline, content-based recommendation, NLP model integration, and third-party API use. It is an educational project and is **not** production-hardened (see [Known Limitations](#known-limitations)).

---

## Key Features

- **User accounts.** Registration, login and logout, with scrypt-hashed passwords (Werkzeug) and Flask-Login sessions.
- **Catalog browsing.** Paginated catalog (12 tracks per page) ordered by popularity, with genre filtering and text search over track name and artist. A live-search dropdown also queries a JSON endpoint.
- **Track detail pages.** Metadata, audio-feature bars (danceability, energy, acousticness, instrumentalness, liveness, valence), tempo, duration, popularity, and musical key.
- **Similar-track recommendations.** Content-based: nearest tracks by cosine similarity of audio features, shown on each track page.
- **Personalized recommendations.** Computed from the logged-in user's own **ratings** (see [below](#b-personalized-rating-based-recommendations)).
- **Ratings and profile.** Rate any track 1-5 (re-rating updates the previous value). The profile page shows rating statistics, personalized suggestions, the rated-songs list and recent listening history. The profile is read-only; there is no profile editing.
- **Listening history.** A history row is recorded whenever a logged-in user opens `/listen/<id>`. It is displayed on the profile page but **is not used by any recommendation algorithm**.
- **Emotion-based chatbot.** Single-turn mood classification with predefined replies and rule-based song suggestions (see [below](#emotion-based-music-chatbot)).
- **YouTube integration.** YouTube Data API v3 is used to look up a video ID and thumbnail for a track. Thumbnail URLs are cached in the database. Playback opens the video on youtube.com in a new tab; there is no embedded player.
- **Light/dark theme** with the choice saved in the browser, and a **responsive** Bootstrap 5 layout.

### Screenshots

| | |
|---|---|
| **Profile** | **Song detail** |
| ![profile_page](https://github.com/user-attachments/assets/b893bc69-46b2-441b-847e-03e06eefae46) | ![song_detail_page](https://github.com/user-attachments/assets/61187909-63f9-468a-aec7-e1e2744ee339) |
| **Personalized suggestions** | **Chatbot** |
| ![personalized_suggestions_page](https://github.com/user-attachments/assets/d7025b42-258b-4cb3-a3ad-67b428621eda) | ![chatbot_and_its_responses](https://github.com/user-attachments/assets/8fcf72ec-b80f-449d-a4d3-d4f31d70a102) |
| **Main page (light)** | **Main page (dark)** |
| ![mainpage_light](https://github.com/user-attachments/assets/a82c2b3f-592e-4345-afa4-c5a17ffa5728) | ![mainpage_dark](https://github.com/user-attachments/assets/32dafbf6-f7e6-4479-a237-d91293b72d96) |

---

## How It Works

The backend is a server-rendered Flask application. Almost all backend code lives in one file, `müzik-öneri/app.py`. Pages are Jinja2 templates; two small JSON endpoints (`/api/search`, `/api/chatbot`) serve JavaScript on the page.

```mermaid
flowchart LR
    Browser["Browser<br/>Jinja2 pages, Bootstrap 5,<br/>vanilla JavaScript"]

    subgraph Flask["Flask application (müzik-öneri/app.py)"]
        Routes["Routes<br/>catalog, auth, rating,<br/>profile, chatbot, JSON APIs"]
        Rec["SpotifyRecommendationSystem<br/>in-memory cosine similarity"]
        ML["Emotion classifier<br/>Hugging Face pipeline"]
        YT["YouTube search helper"]
        ORM["Flask-SQLAlchemy models"]
    end

    DB[("SQLite<br/>instance/music_recommender.db")]
    CSV[["spotify_songs.csv<br/>(imported when the Track table is empty)"]]
    HF["Hugging Face Hub<br/>(model download on first run)"]
    YTAPI["YouTube Data API v3"]

    Browser <-->|"HTML, forms, fetch JSON"| Routes
    Routes --> ORM
    ORM <--> DB
    Routes --> Rec
    Rec -->|"loads all tracks at startup"| ORM
    Routes --> ML
    ML -.->|"model weights"| HF
    Routes --> YT
    YT --> YTAPI
    CSV -->|"one-time import"| ORM
```

### Application startup

Importing `app.py` performs substantial work, in this order:

1. Initialize Flask, configuration, SQLAlchemy and Flask-Login.
2. Load the emotion-classification model (downloaded from Hugging Face on first run).
3. Create database tables (`db.create_all()`).
4. Import `spotify_songs.csv` if the `Track` table is empty.
5. Build the in-memory recommender, including a full track-by-track cosine similarity matrix.

Step 5 is memory-intensive: for 26,229 tracks a float64 matrix has a theoretical size of about **5.13 GiB**. See [Getting Started](#getting-started) and [Known Limitations](#known-limitations).

---

## Recommendation Algorithms

Both recommenders live in the class `SpotifyRecommendationSystem` in `müzik-öneri/app.py` and share the same 12 audio features:

`danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_min`

(`duration_min` is derived from the dataset's `duration_ms`.) Genre, popularity and artist are **not** used as features.

```mermaid
flowchart TD
    subgraph Startup["At startup"]
        A["Load all tracks from SQLite"] --> B["Build matrix of the 12 raw audio features<br/>(no scaling)"]
        B --> C["Compute N x N cosine similarity matrix"]
    end

    subgraph Similar["Similar songs: GET /track/id"]
        D["Look up the track's row in the matrix"] --> E["Sort by similarity, skip the first entry<br/>(assumed to be the track itself), take top 5"]
    end

    subgraph Personal["Personalized: /recommendations and /profile"]
        F["Read the user's ratings"] --> G["weight = (rating - 1) / 4"]
        G --> H["Weighted-average feature vector<br/>= the user's taste profile"]
        H --> I["Cosine similarity of the profile<br/>against every track"]
        I --> J["Exclude tracks the user already rated"]
        J --> K["Top 12 (recommendations page)<br/>or top 6 (profile page)"]
    end

    C -.-> D
    B -.-> H
```

### Content-Based Filtering

`get_recommendations_by_track()` finds tracks that resemble a given track. Every track is a 12-dimensional vector of its audio features. At startup the application computes a **precomputed cosine similarity matrix** over all tracks. A request reads the row for the chosen track, sorts it, and returns the five most similar other tracks. This powers the "Similar Songs" list on each track page.

> **Important limitation:** the features are used as raw values. There is no scaling or normalization before cosine similarity (the variable `features_scaled` holds unscaled data). Because `tempo` (around 120 BPM) is numerically far larger than the 0-1 features, it dominates the similarity calculation. See [Known Limitations](#known-limitations).

### Personalized Rating-Based Recommendations

`user_based_recommendations()` builds recommendations from the **current user's own ratings**:

1. Each rating is converted to a weight with `(rating - 1) / 4` (1 star = 0.0, 3 stars = 0.5, 5 stars = 1.0).
2. The audio-feature vectors of the rated tracks are combined into a **weighted-average vector**, the user's taste profile.
3. Cosine similarity between this profile and every track in the catalog is computed.
4. Tracks the user has already rated are excluded, and the highest-scoring remaining tracks are returned.

This is a **content-based user-profile** approach. It is **not collaborative filtering**: other users' ratings are never used and no similar users are identified. A 1-star rating has zero weight, so it does not act as a negative signal; it only removes that track from the candidates.

**Listening history is not used** by either algorithm. **K-Nearest Neighbors is not used**: the code creates and fits a `NearestNeighbors` model, but it is never queried, so no results come from it.

---

## Emotion-Based Music Chatbot

The chatbot (`/chatbot`, backed by `POST /api/chatbot`) is a **single-turn emotion classifier** with predefined replies. It is not a generative or LLM-based assistant, has no conversation memory, and does not answer general questions or FAQs.

```mermaid
sequenceDiagram
    actor U as User
    participant JS as chatbot.html (JavaScript)
    participant API as /api/chatbot
    participant HF as Hugging Face pipeline
    participant DB as SQLite
    participant YT as YouTube API

    U->>JS: types how they feel
    JS->>API: POST message as JSON
    API->>HF: classify text
    HF-->>API: score for each emotion label
    API->>API: pick top emotion, choose one predefined reply
    API->>DB: filter tracks by audio-feature rules, up to 50 candidates
    API->>API: randomly choose up to 5 tracks
    opt track has no cached thumbnail
        API->>YT: search video, save thumbnail URL
    end
    API-->>JS: reply, emotion, recommended tracks
    JS-->>U: chat bubble and song cards
```

How it works:

- **Model.** A Hugging Face Transformers `text-classification` pipeline using `zafercavdar/distilbert-base-turkish-cased-emotion`, a DistilBERT model. The weights are downloaded on first run and are not stored in the repository. The model requires PyTorch.
- **Language caveat.** The model is configured as a **Turkish** emotion classifier, while the current UI and predefined replies are **English**. How well it classifies English input has not been validated.
- **Replies.** The highest-scoring emotion selects one of three predefined English messages.
- **Songs.** The emotion maps to hand-written SQL filters on audio features (for example, `joy` uses high valence and energy; `sadness` uses low valence and energy). Up to 50 matching tracks are fetched and **up to five are chosen at random**.
- **Fallbacks.** If the model is not loaded or classification fails, the user gets a generic reply and random tracks.

---

## Dataset

The catalog comes from `müzik-öneri/spotify_songs.csv`, which has about **32,833 rows and 23 columns**.

| Category | Columns |
|---|---|
| Track identity | `track_id`, `track_name`, `track_artist`, album id / name / release date |
| Playlist | `playlist_name`, `playlist_id`, `playlist_genre`, `playlist_subgenre` |
| Popularity | `track_popularity` |
| Audio features | `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms` |

**Import process** (`load_spotify_data()`, runs only when the `Track` table is empty):

1. Read the CSV with pandas.
2. Remove rows with missing values.
3. Convert `duration_ms` to `duration_min`.
4. Remove duplicate Spotify track IDs.
5. Remove duplicate track-name / artist combinations.
6. Insert the resulting records into SQLite.

Album and playlist metadata columns are not imported. The shipped database contains **26,229 track records**. The dataset has six genres: pop, rap, rock, latin, r&b and edm.

> **Provenance and license:** the source, ownership and license of `spotify_songs.csv` are **not documented in this repository**. Check the terms of the original data source before reusing or redistributing it.

---

## Database Design

SQLite, accessed through Flask-SQLAlchemy. Tables are created automatically with `db.create_all()`; there is no migration tool.

```mermaid
erDiagram
    USER ||--o{ RATING : gives
    USER ||--o{ LISTENING_HISTORY : generates
    TRACK ||--o{ RATING : receives
    TRACK ||--o{ LISTENING_HISTORY : appears_in

    USER {
        int id PK
        string username UK
        string email UK
        string password_hash
        datetime created_at
    }
    TRACK {
        int id PK
        string track_id UK
        string track_name
        string track_artist
        string playlist_genre
        string playlist_subgenre
        float audio_features "12 numeric columns"
        int track_popularity
        string thumbnail_url
    }
    RATING {
        int id PK
        int user_id FK
        int track_id FK
        int rating
        datetime created_at
    }
    LISTENING_HISTORY {
        int id PK
        int user_id FK
        int track_id FK
        datetime listened_at
    }
```

| Table / model | Stores |
|---|---|
| `User` | Account: unique username and e-mail, password hash, creation time. |
| `Track` | One catalog song: name, artist, genre and subgenre, the audio features, popularity, and a lazily filled `thumbnail_url` cached from YouTube. |
| `Rating` | One user's 1-5 rating of one track. The 1-5 range is checked in the route, not by a database constraint. |
| `ListeningHistory` | One row each time a logged-in user opens a track's listen page. |

**Two different track identifiers:** `Track.id` is the internal integer primary key. It is used in URLs (`/track/<id>`), in foreign keys, and by the recommender. `Track.track_id` is Spotify's string identifier from the CSV. `Rating.track_id` and `ListeningHistory.track_id` reference `Track.id`, **not** the Spotify string.

---

## Tech Stack

Versions are the ones pinned in `müzik-öneri/requirements.txt`. "Unpinned" means the code imports the package but `requirements.txt` does not declare it.

| Layer | Technology | Role | Declared in `requirements.txt` |
|---|---|---|---|
| Language | Python | Backend | n/a (3.10+ required by the pinned numpy, see below) |
| Web | Flask 3.1.0 | Routing, templating, sessions | Yes |
| Web | Werkzeug 3.1.3 | Password hashing, dev server | Yes |
| Auth | Flask-Login | Login sessions, `@login_required` | **No (missing)** |
| ORM | Flask-SQLAlchemy | Models and queries | **No (missing)** |
| Database | SQLite | Storage | built into Python |
| Data | pandas 2.2.3 | CSV import and cleaning, profile statistics | Yes |
| Data | NumPy 2.2.4 | Feature arrays | Yes |
| ML | scikit-learn 1.6.1 | `cosine_similarity` (used); `NearestNeighbors` (fitted, unused) | Yes |
| NLP | Hugging Face Transformers 4.51.3 | Emotion-classification pipeline | Yes |
| NLP | PyTorch (`torch`) | Backend the pipeline is forced to use (`framework="pt"`) | **No (missing)** |
| Config | python-dotenv 1.1.0 | Loads `.env` | Yes |
| External API | YouTube Data API v3 via `google-api-python-client` | Video and thumbnail search | **No (missing)** |
| Frontend | Jinja2, HTML, CSS | Server-rendered pages, inline CSS per template | via Flask |
| Frontend | Bootstrap 5.3.0-alpha1, Font Awesome 6.1.1, Montserrat font | Layout, icons, typography (loaded from CDNs) | n/a |
| Frontend | Vanilla JavaScript | Theme toggle, live search, rating stars, chat UI | n/a |

Also in `requirements.txt` but **not needed**: `sklearn==0.0` (a deprecated alias for scikit-learn, redundant with `scikit-learn`) and `dotenv==0.9.9` (redundant with `python-dotenv`). Neither is imported by name. jQuery is loaded by the base template but not used.

---

## Project Structure

```
ai_music_recommender/
├── README.md
├── .gitignore
└── müzik-öneri/                                # the application
    ├── app.py                                  # backend: config, models, routes, recommender,
    │                                           #   CSV import, chatbot, YouTube helper
    ├── requirements.txt                        # incomplete, see Getting Started
    ├── spotify_songs.csv                       # source dataset
    ├── instance/
    │   └── music_recommender.db                # SQLite database (created/seeded on startup)
    ├── static/
    │   ├── chat.jpeg                           # chatbot avatar
    │   └── music.jpeg                          # logo / favicon
    ├── templates/
    │   ├── base.html                           # layout, navbar, theme toggle, live search
    │   ├── index.html                          # catalog home
    │   ├── track_detail.html                   # track page, rating form, similar songs
    │   ├── listen.html                         # listen page (link to YouTube)
    │   ├── recommendations.html                # personalized recommendations
    │   ├── profile.html                        # profile, stats, history
    │   ├── chatbot.html                        # chatbot UI
    │   ├── login.html
    │   └── register.html
    └── screenshots/                            # UI screenshots
```

The backend is deliberately simple: no blueprints, application factory, service or repository layer, and no automated tests.

---

## Getting Started

> **Note:** the instructions below were written from reading the source code and dependency file. They have **not** been verified by a fresh installation or run.

### Prerequisites

- **Python 3.10 or newer.** The pinned `numpy==2.2.4` requires it.
- Internet access on first run (to download the Hugging Face model, and for the CDN-hosted CSS/JS).
- **Several GiB of free RAM.** The in-memory similarity matrix for 26,229 tracks is about 5.13 GiB in float64, on top of the model and the interpreter. With `debug=True` Flask's reloader may run the startup a second time in a child process.
- A **YouTube Data API v3 key** (optional, see below).

### 1. Clone and enter the application directory

```bash
git clone https://github.com/aregcodingtech0123/ai_music_recommender
cd ai_music_recommender/müzik-öneri
```

The application must be started from the `müzik-öneri` directory, because the CSV is opened with a relative path.

### 2. Create a virtual environment

```bash
python -m venv venv
```

- Windows (PowerShell): `.\venv\Scripts\Activate.ps1`
- Windows (CMD): `venv\Scripts\activate.bat`
- macOS / Linux: `source venv/bin/activate`

### 3. Install dependencies

**`requirements.txt` does not declare every package the application imports, so `pip install -r requirements.txt` alone is not expected to give a working installation.** Its `sklearn==0.0` entry is a deprecated alias that may fail to install.

Instead, install the packages the code actually uses. The first four lines reuse the pinned versions; the versions of the last three were not recorded by the original authors:

```bash
pip install pandas==2.2.3 numpy==2.2.4 flask==3.1.0 werkzeug==3.1.3 \
            scikit-learn==1.6.1 python-dotenv==1.1.0 transformers==4.51.3
pip install flask-login flask-sqlalchemy google-api-python-client
```

**PyTorch is also required** (the emotion pipeline is created with `framework="pt"`). The correct command depends on your operating system and CPU/GPU, so use the selector in the official instructions: <https://pytorch.org/get-started/locally/>.

If PyTorch is missing or the model cannot be downloaded, the application still starts, but the emotion classifier does not load (the error is swallowed) and the chatbot falls back to a generic reply with random songs.

### 4. Configure the YouTube API key (optional)

The only environment variable the application reads is `YOUTUBE_API_KEY`. Create a file named `.env` in `müzik-öneri/` (it is listed in `.gitignore`; never commit it):

```env
YOUTUBE_API_KEY=your_youtube_api_key_here
```

Create a key for **YouTube Data API v3** in the [Google Cloud Console](https://console.cloud.google.com/). Without a key the application still starts, but video search and thumbnail retrieval do not work: cards show placeholders and the listen page reports that no video was found. YouTube search requests consume API quota, and a catalog page can trigger up to 12 of them while thumbnails are missing.

> The Flask secret key is **not** configurable. The code generates a random `SECRET_KEY` at every start, so users are logged out whenever the server restarts.

### 5. Database initialization and run

There is no separate setup command. On startup the application creates the tables, imports `spotify_songs.csv` if the `Track` table is empty, and builds the recommender:

```bash
python app.py
```

Open <http://127.0.0.1:5000>. Startup can take a while and use a lot of memory (see above). The server runs with `debug=True`, which is for development only.

If `instance/music_recommender.db` is not present in your copy (`.gitignore` excludes `instance/*.db`), it is created and seeded from the CSV on the first run (about 26,000 inserts).

---

## Known Limitations

This is a student capstone project, and the points below are known.

**Recommendation**
- **Audio features are not scaled** before cosine similarity, so **`tempo` dominates** the similarity calculation and similarity scores are compressed close to 1.0.
- The personalized recommender is **not collaborative filtering**; it uses only the current user's ratings.
- **Listening history is recorded but not used** for recommendations.
- A **`NearestNeighbors` (KNN) model is built but never queried**.
- A 1-star rating carries no negative weight.

**Chatbot**
- It uses **predefined responses and rule-based music filtering**; it is not generative and has no conversation memory.
- The classifier is a **Turkish** model used with an English UI; English quality is unvalidated.
- The **`surprise` branch references attributes that do not exist on the `Track` model** (`time_signature`, `key_confidence`, `mode_confidence`), so it is expected to fail with a server error.
- `/api/chatbot` does not require login, although the chat page does.

**Platform and setup**
- **Startup builds a large similarity matrix** (about 5.13 GiB in float64 for the shipped catalog) at import time. No optimization or production deployment setup is included.
- **`requirements.txt` is incomplete** (Flask-Login, Flask-SQLAlchemy, google-api-python-client and PyTorch are missing) and contains two redundant stub entries.
- The random per-start `SECRET_KEY` invalidates sessions on every restart.
- **YouTube playback opens an external page**; there is no embedded player. Thumbnails are YouTube video thumbnails (the first search hit), not album art.

**UI and security notes useful to developers**
- No CSRF protection on forms; logout is a GET request.
- The login `next` redirect check accepts `//host`-style values.
- `base.html` references a missing `static/js/main.js`, and the "Rate the song" link on the listen page points to a POST-only route.
- The "Remember Me" checkbox on the login form has no effect.
- There are no automated tests or database migrations.

---

## Team

This project was developed by a **team of four students** as a university Senior Capstone / Graduation Project.

---

## License

**No explicit open-source license has been provided with this repository**; there is no `LICENSE` file. The project was created for educational purposes. If you want to reuse the code, contact the authors first. The licensing of the dataset (`spotify_songs.csv`) is likewise **not documented here**.
