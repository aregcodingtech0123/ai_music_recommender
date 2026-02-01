# app.py (Ana uygulama dosyası)
from flask import Flask, render_template, redirect, url_for, request, flash, jsonify, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import googleapiclient.discovery
import json
import datetime
from dotenv import load_dotenv
import secrets
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import random
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.sql import func  # Add this import
from flask import jsonify, request
from sqlalchemy import or_


# .env dosyasından çevre değişkenlerini yükle
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(24)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///music_recommender.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# YouTube API anahtarını çevre değişkenlerinden al
YOUTUBE_API_KEY = os.getenv('YOUTUBE_API_KEY')

# Veritabanı ve login yöneticisi oluştur
db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Bu sayfayı görüntülemek için lütfen giriş yapın.'


# Veri modelleri
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    # İlişkiler
    ratings = db.relationship('Rating', backref='user', lazy=True)
    listening_history = db.relationship('ListeningHistory', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'


class Track(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    track_id = db.Column(db.String(50), unique=True, nullable=False)
    track_name = db.Column(db.String(200), nullable=False)
    track_artist = db.Column(db.String(200), nullable=False)
    playlist_genre = db.Column(db.String(50))
    playlist_subgenre = db.Column(db.String(50))
    danceability = db.Column(db.Float)
    energy = db.Column(db.Float)
    key = db.Column(db.Integer)
    loudness = db.Column(db.Float)
    mode = db.Column(db.Integer)
    speechiness = db.Column(db.Float)
    acousticness = db.Column(db.Float)
    instrumentalness = db.Column(db.Float)
    liveness = db.Column(db.Float)
    valence = db.Column(db.Float)
    tempo = db.Column(db.Float)
    duration_min = db.Column(db.Float)
    track_popularity = db.Column(db.Integer)
    thumbnail_url = db.Column(db.String(255))

    # İlişkiler
    ratings = db.relationship('Rating', backref='track', lazy=True)
    listening_history = db.relationship('ListeningHistory', backref='track', lazy=True)

    def __repr__(self):
        return f'<Track {self.track_name} by {self.track_artist}>'

    def to_dict(self):
        """Track modelini sözlüğe dönüştür"""
        return {
            'track_id': self.track_id,
            'track_name': self.track_name,
            'track_artist': self.track_artist,
            'playlist_genre': self.playlist_genre,
            'danceability': self.danceability,
            'energy': self.energy,
            'key': self.key,
            'loudness': self.loudness,
            'mode': self.mode,
            'speechiness': self.speechiness,
            'acousticness': self.acousticness,
            'instrumentalness': self.instrumentalness,
            'liveness': self.liveness,
            'valence': self.valence,
            'tempo': self.tempo,
            'duration_min': self.duration_min,
            'track_popularity': self.track_popularity
        }


class Rating(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    track_id = db.Column(db.Integer, db.ForeignKey('track.id'), nullable=False)
    rating = db.Column(db.Integer, nullable=False)  # 1-5 arası derecelendirme
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def __repr__(self):
        return f'<Rating {self.rating} for Track {self.track_id} by User {self.user_id}>'


class ListeningHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    track_id = db.Column(db.Integer, db.ForeignKey('track.id'), nullable=False)
    listened_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def __repr__(self):
        return f'<ListeningHistory User {self.user_id} - Track {self.track_id}>'


# Flask-Login için kullanıcı yükleme fonksiyonu
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Öneri sistemi sınıfı
class SpotifyRecommendationSystem:
    def __init__(self, feature_columns):
        """
        Spotify veri seti için öneri sistemi başlatma

        Parameters:
        - feature_columns: Önerilerde kullanılacak özellik sütunları
        """
        self.feature_columns = feature_columns
        self.features_scaled = None
        self.track_indices = None
        self.similarity_matrix = None
        self.nn_model = None
        self.initialized = False

    def initialize_model(self):
        """Öneri modeli için veri yapılarını hazırla"""
        if self.initialized:
            return

        # Tüm şarkıları veritabanından çek
        tracks = Track.query.all()

        if not tracks:
            print("Veri tabanında şarkı bulunamadı. Model başlatılamadı.")
            return

        # Veri çerçevesi oluştur
        data = []
        for track in tracks:
            track_dict = track.to_dict()
            track_dict['id'] = track.id  # Veritabanı ID'sini ekle
            data.append(track_dict)

        df = pd.DataFrame(data)

        # Özellik matrisinin oluşturulması
        self.features_scaled = df[self.feature_columns].values

        # Şarkı ID'leri ve indeksler arasında eşleşme
        self.track_indices = {row['id']: idx for idx, row in df.iterrows()}
        self.indices_track = {idx: row['id'] for idx, row in df.iterrows()}

        # Benzerlik matrisinin hesaplanması
        self.similarity_matrix = cosine_similarity(self.features_scaled)

        # KNN modeli oluşturma (alternatif yaklaşım)
        self.nn_model = NearestNeighbors(n_neighbors=20, algorithm='auto', metric='cosine')
        self.nn_model.fit(self.features_scaled)

        self.initialized = True
        print("Model başarıyla başlatıldı.")

    def get_recommendations_by_track(self, track_id, top_n=5):
        """Belirli bir şarkıya benzer şarkıları öner"""
        if not self.initialized:
            self.initialize_model()

        if track_id not in self.track_indices:
            return []

        # Şarkının indeksini bul
        idx = self.track_indices[track_id]

        # Benzerlik skorlarını al
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))

        # Kendisi hariç en benzer şarkıları sırala
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        similarity_scores = similarity_scores[1:top_n + 1]

        # Önerilen şarkı indekslerini al
        track_indices = [i[0] for i in similarity_scores]

        # Önerilen şarkıların bilgilerini topla
        recommended_tracks = []
        for i in track_indices:
            db_track_id = self.indices_track[i]
            track = Track.query.get(db_track_id)
            if track:
                similarity = similarity_scores[track_indices.index(i)][1]
                recommended_tracks.append({
                    'id': track.id,
                    'track_id': track.track_id,
                    'track_name': track.track_name,
                    'track_artist': track.track_artist,
                    'playlist_genre': track.playlist_genre,
                    'similarity_score': similarity
                })

        return recommended_tracks

    def user_based_recommendations(self, user_ratings, top_n=5):
        """
        Kullanıcı derecelendirmelerine göre şarkı önerileri yap

        Parameters:
        - user_ratings: (track_id, rating) şeklinde tuple listesi
        - top_n: Döndürülecek öneri sayısı
        """
        if not self.initialized:
            self.initialize_model()

        # Şarkı ID'lerini ve derecelendirmeleri ayır
        rated_track_ids = [track_id for track_id, _ in user_ratings]

        # Kullanıcının derecelendirdiği ve veritabanında bulunan şarkıları filtrele
        valid_ratings = [(track_id, rating) for track_id, rating in user_ratings
                         if track_id in self.track_indices]

        if not valid_ratings:
            return []

        # Derecelendirmeleri normalize et (1-5 ölçeğinden 0-1 ölçeğine)
        normalized_ratings = [(track_id, (rating - 1) / 4) for track_id, rating in valid_ratings]

        # Derecelendirmelere göre ağırlıklı ortalama özellik vektörü oluştur
        user_profile = np.zeros_like(self.features_scaled[0])
        total_weight = 0

        for track_id, weight in normalized_ratings:
            idx = self.track_indices[track_id]
            user_profile += weight * self.features_scaled[idx]
            total_weight += weight

        if total_weight > 0:
            user_profile = user_profile / total_weight

        # Tüm şarkıların kullanıcı profili ile benzerliğini hesapla
        similarities = cosine_similarity([user_profile], self.features_scaled)[0]

        # Derecelendirilen şarkıları hariç tut
        similarity_scores = [(self.indices_track[i], score) for i, score in enumerate(similarities)
                             if self.indices_track[i] not in rated_track_ids]

        # En yüksek benzerlik skoruna sahip şarkıları sırala
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[:top_n]

        # Önerilen şarkıların bilgilerini topla
        recommended_tracks = []
        for db_track_id, similarity in similarity_scores:
            track = Track.query.get(db_track_id)
            if track:
                recommended_tracks.append({
                    'id': track.id,
                    'track_id': track.track_id,
                    'track_name': track.track_name,
                    'track_artist': track.track_artist,
                    'playlist_genre': track.playlist_genre,
                    'similarity_score': similarity
                })

        return recommended_tracks


# Öneri sistemi örneği oluştur
feature_columns = ['danceability', 'energy', 'key', 'loudness', 'mode',
                   'speechiness', 'acousticness', 'instrumentalness',
                   'liveness', 'valence', 'tempo', 'duration_min']
recommender = SpotifyRecommendationSystem(feature_columns)


# YouTube API ile video arama yardımcı fonksiyonu
def search_youtube(query, max_results=1):
    """
    YouTube API kullanarak video ara

    Parameters:
    - query: Arama sorgusu
    - max_results: Döndürülecek maksimum sonuç sayısı

    Returns:
    - YouTube video ID'lerinin listesi
    """
    if not YOUTUBE_API_KEY:
        print("YouTube API anahtarı bulunamadı!")
        return None

    youtube = googleapiclient.discovery.build(
        "youtube", "v3", developerKey=YOUTUBE_API_KEY
    )

    request = youtube.search().list(
        part="id,snippet",
        q=query,
        type="video",
        maxResults=max_results,
        videoEmbeddable="true"
    )

    try:
        response = request.execute()

        if 'items' in response and response['items']:
            video_ids = [item['id']['videoId'] for item in response['items']]
            return video_ids[0] if max_results == 1 else video_ids
        else:
            return None
    except Exception as e:
        print(f"YouTube API hatası: {e}")
        return None


def search_youtube_with_thumbnail(query, max_results=1):
    """
    YouTube API kullanarak video ara ve thumbnail bilgisini de döndür

    Parameters:
    - query: Arama sorgusu
    - max_results: Döndürülecek maksimum sonuç sayısı

    Returns:
    - YouTube video ID ve thumbnail bilgilerini içeren sözlük
    """
    if not YOUTUBE_API_KEY:
        print("YouTube API anahtarı bulunamadı!")
        return None

    youtube = googleapiclient.discovery.build(
        "youtube", "v3", developerKey=YOUTUBE_API_KEY
    )

    request = youtube.search().list(
        part="id,snippet",
        q=query,
        type="video",
        maxResults=max_results,
        videoEmbeddable="true"
    )

    try:
        response = request.execute()

        if 'items' in response and response['items']:
            first_item = response['items'][0]
            video_id = first_item['id']['videoId']

            # En yüksek kaliteli thumbnail'i al
            thumbnails = first_item['snippet']['thumbnails']
            thumbnail_url = thumbnails.get('high', {}).get('url') or \
                            thumbnails.get('medium', {}).get('url') or \
                            thumbnails.get('default', {}).get('url')

            return {
                'video_id': video_id,
                'thumbnail_url': thumbnail_url
            }
        else:
            return None
    except Exception as e:
        print(f"YouTube API hatası: {e}")
        return None

# Rotalar
@app.route('/')
def index():
    page = request.args.get('page', 1, type=int)
    per_page = 12

    # Filtreleme için parametreleri al
    user_search_query = request.args.get('search', '')  # Değişken adını değiştirdim
    genre_filter = request.args.get('genre', '')

    # Sorgu oluştur
    query = Track.query

    if user_search_query:  # Kullanıcı araması
        query = query.filter(
            (Track.track_name.like(f'%{user_search_query}%')) |
            (Track.track_artist.like(f'%{user_search_query}%'))
        )

    if genre_filter:
        query = query.filter_by(playlist_genre=genre_filter)

    # Türleri listeleme için al
    genres = db.session.query(Track.playlist_genre).distinct().all()
    genres = [genre[0] for genre in genres if genre[0]]

    # Sayfalandırma
    tracks_pagination = query.order_by(Track.track_popularity.desc()).paginate(page=page, per_page=per_page,
                                                                               error_out=False)
    tracks = tracks_pagination.items

    # Her parça için thumbnail kontrolü ve güncelleme
    for track in tracks:
        if not track.thumbnail_url:  # Sadece thumbnail yoksa API'yi çağır
            youtube_search_query = f"{track.track_artist} {track.track_name} official audio"  # Farklı değişken adı
            thumbnail_info = search_youtube_with_thumbnail(youtube_search_query)

            if thumbnail_info and 'thumbnail_url' in thumbnail_info:
                track.thumbnail_url = thumbnail_info['thumbnail_url']
                db.session.commit()  # Veritabanına kaydet

    return render_template('index.html',
                           tracks=tracks,
                           pagination=tracks_pagination,
                           genres=genres,
                           current_genre=genre_filter,
                           search_query=user_search_query)  # Orijinal kullanıcı aramasını geri döndür


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if user and user.check_password(password):
            login_user(user)
            next_page = request.args.get('next', '')

            if not next_page or not next_page.startswith('/'):
                next_page = url_for('index')

            flash('You have successfully logged in!', 'success')
            return redirect(next_page)
        else:
            flash('Username or password is incorrect!', 'danger')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        # Doğrulamalar
        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return render_template('register.html')

        if User.query.filter_by(username=username).first():
            flash('This username is already in use!', 'danger')
            return render_template('register.html')

        if User.query.filter_by(email=email).first():
            flash('This email address is already in use!', 'danger')
            return render_template('register.html')

        # Yeni kullanıcı oluştur
        new_user = User(username=username, email=email)
        new_user.set_password(password)

        db.session.add(new_user)
        db.session.commit()

        flash('Your account has been successfully created! You can log in now..', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have successfully logged out!', 'success')
    return redirect(url_for('index'))


@app.route('/profile')
@login_required
def profile():
    # Kullanıcının derecelendirmelerini al
    user_ratings = Rating.query.filter_by(user_id=current_user.id).all()

    # Derecelendirme istatistikleri
    rating_stats = {}
    if user_ratings:
        ratings_df = pd.DataFrame([(r.rating, Track.query.get(r.track_id).playlist_genre)
                                   for r in user_ratings if Track.query.get(r.track_id)],
                                  columns=['rating', 'genre'])

        # Tür bazında ortalama puanlar
        if not ratings_df.empty:
            genre_ratings = ratings_df.groupby('genre')['rating'].agg(['mean', 'count']).reset_index()
            genre_ratings = genre_ratings.sort_values('count', ascending=False)
            rating_stats['genres'] = genre_ratings.to_dict('records')

            # Genel ortalama puan
            rating_stats['average'] = ratings_df['rating'].mean()

            # En çok dinlenen tür
            top_genre = genre_ratings.iloc[0]['genre'] if len(genre_ratings) > 0 else 'Veri yok'
            rating_stats['top_genre'] = top_genre

        # YENİ EKLENEN: Kullanıcının oy verdiği şarkılar listesi
        rated_songs = []
        for rating in user_ratings:
            track = Track.query.get(rating.track_id)
            if track:
                rated_songs.append({
                    'track_name': track.track_name,
                    'rating': rating.rating
                })

        # En yüksek oydan düşüğe sırala (opsiyonel)
        rated_songs.sort(key=lambda x: x['rating'], reverse=True)
        rating_stats['rated_songs'] = rated_songs

    # Dinleme geçmişini al
    listening_history = db.session.query(
        ListeningHistory, Track
    ).join(
        Track, ListeningHistory.track_id == Track.id
    ).filter(
        ListeningHistory.user_id == current_user.id
    ).order_by(
        ListeningHistory.listened_at.desc()
    ).limit(10).all()

    # Kullanıcı bazlı önerileri al
    user_track_ratings = [(r.track_id, r.rating) for r in user_ratings]

    recommendations = []
    if user_track_ratings:
        recommendations = recommender.user_based_recommendations(user_track_ratings, top_n=6)

    return render_template('profile.html',
                           user=current_user,
                           rating_stats=rating_stats,
                           listening_history=listening_history,
                           recommendations=recommendations)



@app.route('/track/<int:track_id>')
def track_detail(track_id):
    track = Track.query.get_or_404(track_id)

    # Şarkıya benzer şarkıları öner
    similar_tracks = recommender.get_recommendations_by_track(track.id, top_n=5)

    # Kullanıcı derecelendirmesini kontrol et
    user_rating = None
    if current_user.is_authenticated:
        rating = Rating.query.filter_by(user_id=current_user.id, track_id=track.id).first()
        if rating:
            user_rating = rating.rating

    return render_template('track_detail.html',
                           track=track,
                           similar_tracks=similar_tracks,
                           user_rating=user_rating)


@app.route('/listen/<int:track_id>')
@login_required
def listen_track(track_id):
    track = Track.query.get_or_404(track_id)

    # Şarkıyı YouTube'da ara
    search_query = f"{track.track_name} {track.track_artist} audio"

    # YouTube API'den video ID ve thumbnail bilgisini al
    youtube_data = search_youtube_with_thumbnail(search_query)
    video_id = None
    thumbnail_url = None

    if youtube_data:
        video_id = youtube_data['video_id']
        thumbnail_url = youtube_data['thumbnail_url']

    # Kullanıcı girişi yapmışsa dinleme geçmişine ekle
    if current_user.is_authenticated:
        listening_record = ListeningHistory(user_id=current_user.id, track_id=track.id)
        db.session.add(listening_record)
        db.session.commit()

    return render_template('listen.html', track=track, video_id=video_id, thumbnail_url=thumbnail_url)


@app.route('/rate/<int:track_id>', methods=['POST'])
@login_required
def rate_track(track_id):
    rating_value = request.form.get('rating', type=int)

    if not rating_value or rating_value < 1 or rating_value > 5:
        flash('Invalid rating value!', 'danger')
        return redirect(url_for('track_detail', track_id=track_id))

    # Şarkının var olup olmadığını kontrol et
    track = Track.query.get_or_404(track_id)

    # Mevcut derecelendirmeyi kontrol et
    existing_rating = Rating.query.filter_by(
        user_id=current_user.id, track_id=track.id
    ).first()

    if existing_rating:
        # Mevcut derecelendirmeyi güncelle
        existing_rating.rating = rating_value
        db.session.commit()
        flash('Your review has been updated!', 'success')
    else:
        # Yeni derecelendirme oluştur
        new_rating = Rating(
            user_id=current_user.id,
            track_id=track.id,
            rating=rating_value
        )
        db.session.add(new_rating)
        db.session.commit()
        flash('Your review has been saved!', 'success')

    return redirect(url_for('track_detail', track_id=track_id))


@app.route('/recommendations')
@login_required
def recommendations():
    # Kullanıcının derecelendirmelerini al
    user_ratings = Rating.query.filter_by(user_id=current_user.id).all()
    user_track_ratings = [(r.track_id, r.rating) for r in user_ratings]

    if not user_track_ratings:
        flash('Please rate a few songs first for personalized recommendations.', 'info')
        return redirect(url_for('index'))

    # Kullanıcı bazlı önerileri al
    recommended_tracks = recommender.user_based_recommendations(user_track_ratings, top_n=12)

    # Her bir track için veritabanından tam bilgileri al ve thumbnail kontrolü yap
    tracks = []
    for rec_track in recommended_tracks:
        track = Track.query.get(rec_track['id'])
        if track:
            track_dict = {
                'id': track.id,
                'track_id': track.track_id,
                'track_name': track.track_name,
                'track_artist': track.track_artist,
                'playlist_genre': track.playlist_genre,
                'similarity_score': rec_track.get('similarity_score', 0),
                'thumbnail_url': track.thumbnail_url
            }

            # Eğer thumbnail yoksa YouTube'dan al
            if not track.thumbnail_url:
                query = f"{track.track_name} {track.track_artist}"
                result = search_youtube_with_thumbnail(query)

                if result:
                    track_dict['thumbnail_url'] = result['thumbnail_url']
                    # Veritabanını güncelle
                    track.thumbnail_url = result['thumbnail_url']
                    db.session.commit()

            tracks.append(track_dict)

    return render_template('recommendations.html', tracks=tracks)

@app.route('/api/search', methods=['GET'])
def api_search():
    query = request.args.get('q', '')

    if not query or len(query) < 2:
        return jsonify([])

    # Veritabanında arama yap
    results = Track.query.filter(
        (Track.track_name.like(f'%{query}%')) |
        (Track.track_artist.like(f'%{query}%'))
    ).limit(10).all()

    # Sonuçları JSON formatına dönüştür
    return jsonify([{
        'id': track.id,
        'track_name': track.track_name,
        'track_artist': track.track_artist,
        'playlist_genre': track.playlist_genre
    } for track in results])


# Veriyi yükleme yardımcı fonksiyonu
def load_spotify_data(csv_file='spotify_songs.csv'):
    """CSV dosyasından Spotify verilerini yükle ve veritabanına ekle"""
    try:
        print(f"CSV dosyası yükleniyor: {csv_file}")

        # CSV'yi oku
        df = pd.read_csv(csv_file)

        # NaN değerleri temizle
        df.dropna(inplace=True)

        # Süreyi dakikaya çevir
        df['duration_min'] = df['duration_ms'] / 60000

        # Gereksiz sütunları kaldır
        if 'duration_ms' in df.columns:
            df = df.drop(['duration_ms'], axis=1)

        # Yinelenen şarkıları kaldır
        df = df.drop_duplicates(subset=['track_id'])

        df = df.drop_duplicates(subset=['track_name', 'track_artist'])

        # Veritabanına yükle
        count = 0
        for _, row in df.iterrows():
            # Şarkının zaten veritabanında olup olmadığını kontrol et
            existing_track = Track.query.filter_by(track_id=row['track_id']).first()

            if not existing_track:
                new_track = Track(
                    track_id=row['track_id'],
                    track_name=row['track_name'],
                    track_artist=row['track_artist'],
                    playlist_genre=row['playlist_genre'],
                    playlist_subgenre=row['playlist_subgenre'],
                    danceability=row['danceability'],
                    energy=row['energy'],
                    key=row['key'],
                    loudness=row['loudness'],
                    mode=row['mode'],
                    speechiness=row['speechiness'],
                    acousticness=row['acousticness'],
                    instrumentalness=row['instrumentalness'],
                    liveness=row['liveness'],
                    valence=row['valence'],
                    tempo=row['tempo'],
                    duration_min=row['duration_min'],
                    track_popularity=row['track_popularity']
                )
                db.session.add(new_track)
                count += 1

                # Her 100 şarkıda bir veritabanını güncelle
                if count % 100 == 0:
                    db.session.commit()
                    print(f"{count} şarkı yüklendi.")

        # Kalan şarkıları kaydet
        db.session.commit()
        print(f"Toplam {count} şarkı yüklendi.")

        return True
    except Exception as e:
        print(f"Veri yükleme hatası: {e}")
        return False


# Duygu analiz modeli için global değişkenler
emotion_classifier = None


# Duygu analizi modelini yükle
def load_emotion_model():
    global emotion_classifier
    try:
        print("Duygu analizi modeli yükleniyor...")
        from transformers import pipeline
        emotion_classifier = pipeline(
            "text-classification",
            model='zafercavdar/distilbert-base-turkish-cased-emotion',
            return_all_scores=True,
            framework="pt"  # Explicitly use PyTorch
        )
        print("Duygu analizi modeli başarıyla yüklendi.")
        return True
    except Exception as e:
        print(f" ")
        return False


# Duygu durumuna göre müzik önerisi
def recommend_by_emotion(emotion, top_n=5):
    """
    Duygu durumuna göre şarkı öner

    Parameters:
    - emotion: 'joy', 'sadness', 'love', 'anger', 'fear', 'surprise'
    - top_n: Önerilecek şarkı sayısı

    Returns:
    - Önerilen şarkıların listesi
    """
    if not recommender.initialized:
        recommender.initialize_model()

    # Duygu durumuna göre filtreleme kriterleri
    if emotion == 'joy':
        # Sevinç için yüksek valence ve enerji
        tracks = Track.query.filter(
            Track.valence > 0.7,
            Track.energy > 0.6
        ).order_by(
            Track.valence.desc(),
            Track.energy.desc()
        ).limit(50).all()
    elif emotion == 'love':
        # Aşk için orta valence, düşük tempo, yüksek akustik
        tracks = Track.query.filter(
            Track.valence.between(0.4, 0.7),
            Track.tempo < 120,
            Track.acousticness > 0.5
        ).order_by(
            Track.acousticness.desc()
        ).limit(50).all()
    elif emotion == 'sadness':
        # Üzüntü için düşük valence ve enerji
        tracks = Track.query.filter(
            Track.valence < 0.4,
            Track.energy < 0.5
        ).order_by(
            Track.valence.asc()
        ).limit(50).all()
    elif emotion == 'anger':
        # Öfke için yüksek enerji, düşük valence
        tracks = Track.query.filter(
            Track.energy > 0.7,
            Track.valence < 0.5,
            Track.loudness > -8.0
        ).order_by(
            Track.energy.desc(),
            Track.loudness.desc()
        ).limit(50).all()
    elif emotion == 'fear':
        # Korku için düşük valence, yüksek instrumentalness
        tracks = Track.query.filter(
            Track.valence < 0.3,
            Track.instrumentalness > 0.6
        ).order_by(
            Track.instrumentalness.desc()
        ).limit(50).all()
    elif emotion == 'surprise':
        # Şaşkınlık için değişken özellikler
        tracks = Track.query.filter(
            (Track.time_signature != 4) |
            (Track.key_confidence < 0.5) |
            (Track.mode_confidence < 0.5)
        ).order_by(
            func.random()
        ).limit(50).all()
    else:
        # Varsayılan, genel öneriler
        tracks = Track.query.order_by(func.random()).limit(50).all()

    # Rastgele seçim yaparak, aynı şarkıların sürekli önerilemesini engelle
    if len(tracks) > top_n:
        tracks = random.sample(tracks, top_n)

    return [{
        'id': track.id,
        'track_id': track.track_id,
        'track_name': track.track_name,
        'track_artist': track.track_artist,
        'playlist_genre': track.playlist_genre,
        'valence': track.valence,
        'energy': track.energy
    } for track in tracks]


# Chatbot yanıtları için yardımcı fonksiyon
def get_chatbot_response(user_message):
    """
    Kullanıcının mesajına göre duygu analizi yapar ve uygun yanıt döndürür

    Parameters:
    - user_message: Kullanıcının mesajı

    Returns:
    - Chatbot yanıtı ve duygu durumu
    """
    try:
        # Duygu analizi yap
        prediction = emotion_classifier(user_message)

        # En yüksek olasılıklı duyguyu bul
        emotions = prediction[0]
        dominant_emotion = max(emotions, key=lambda x: x['score'])
        emotion = dominant_emotion['label']
        confidence = dominant_emotion['score']

        # Responses based on sentiment
        responses = {
            'joy': [
                "You look so happy! Here are some songs that will keep you going.",
                "Your energy is great! I found some songs that will suit your beautiful mood.",
                "I like your positive energy! Here are some enjoyable suggestions for you."
            ],
            'love': [
                "You are in a romantic mood. I have selected emotional songs specifically for you.",
                "Love is a beautiful feeling. I have found songs that will deepen these feelings.",
                "I have prepared romantic music suggestions for your loving message."
            ],
            'sadness': [
                "I feel that you are sad. I have selected songs that will comfort you.",
                "Sometimes sadness is necessary. I have found songs that will accompany these feelings.",
                "I would like to recommend songs that will lift your spirits and understand your feelings."
            ],
            'anger': [
                "I understand your anger. I will recommend powerful songs that you can release this energy.",
                "I see that you are angry. Here is music that you can express this feeling.",
                "Sometimes anger needs to be channeled correctly. I have found songs that will help you."],
            'fear': [
                "You look anxious. I will recommend songs that will have a calming effect on you.",
                "I understand your fears. I have chosen music that will relax you.",
                "I have found songs that will calm your anxiety and give you peace."
            ],
            'surprise': [
                "I saw that you are surprised! I have prepared interesting and unusual music suggestions for you.",
                "Unexpected situations are the spice of life. Here is a surprise music selection for you.",
                "I can sense that you are surprised. I will recommend songs that will give you different experiences."
            ]
        }

        # Varsayılan yanıt
        default_response = "I have prepared special music recommendations for you. I hope you like it."

        # Uygun yanıtı seç
        response_list = responses.get(emotion, [default_response])
        response = random.choice(response_list)

        return response, emotion

    except Exception as e:
        print(f"Error creating chatbot response: {e}")
        return "Sorry, there was a problem processing your message. Please try again.", 'neutral'


# Chatbot API rotası
@app.route('/api/chatbot', methods=['POST'])
def chatbot_api():
    user_message = request.json.get('message', '')

    if not user_message.strip():
        return jsonify({
            'response': 'Please enter a message.',
            'emotion': 'neutral',
            'recommendations': []
        })

    # Duygu analizi ve yanıt oluştur
    response, emotion = get_chatbot_response(user_message)

    # Duygu durumuna göre müzik önerileri
    recommendations = recommend_by_emotion(emotion)

    # Thumbnail'ları ekle (song item'da resim kısmının gözükmesi için bu kısım yazıldı)
    enriched_recommendations = []
    for track in recommendations:
        db_track = Track.query.get(track['id'])
        thumbnail_url = db_track.thumbnail_url if db_track else None
        if not thumbnail_url:
            youtube_search_query = f"{track['track_name']} {track['track_artist']} official audio"
            thumbnail_info = search_youtube_with_thumbnail(youtube_search_query)
            if thumbnail_info and 'thumbnail_url' in thumbnail_info:
                thumbnail_url = thumbnail_info['thumbnail_url']
                if db_track:
                    db_track.thumbnail_url = thumbnail_url
                    db.session.commit()  # Veritabanına kaydet
        track['thumbnail_url'] = thumbnail_url or ''
        enriched_recommendations.append(track)

    return jsonify({
        'response': response,
        'emotion': emotion,
        'recommendations': recommendations
    })


# Chatbot sayfası rotası
@app.route('/chatbot')
@login_required
def chatbot_page():
    return render_template('chatbot.html')


@app.route('/api/search', methods=['GET'])
def search_api():
    """Anlık arama için API endpoint'i"""
    query = request.args.get('q', '').strip().lower()

    if not query or len(query) < 2:
        return jsonify([])

    # Veritabanında arama yap
    results = Track.query.filter(
        or_(
            Track.track_name.ilike(f'%{query}%'),
            Track.track_artist.ilike(f'%{query}%')
        )
    ).limit(10).all()  # Sonuçları 10 ile sınırla

    # Sonuçları JSON formatına dönüştür
    search_results = []
    for track in results:
        search_results.append({
            'track_id': track.track_id,
            'track_name': track.track_name,
            'track_artist': track.track_artist,
            'genre': track.playlist_genre,
            'popularity': track.track_popularity
        })

    return jsonify(search_results)


# Model yüklemesini uygulama başlatılırken yap
with app.app_context():
    # Diğer başlatma işlemleri...
    # Duygu analizi modelini yükle
    load_emotion_model()

# Uygulama bağlamını oluştur ve veritabanını hazırla
with app.app_context():
    db.create_all()

    # Veri yoksa CSV'den yükle
    if Track.query.count() == 0:
        load_spotify_data()

    # Öneri sistemini başlat
    recommender.initialize_model()

if __name__ == '__main__':
    app.run(debug=True)