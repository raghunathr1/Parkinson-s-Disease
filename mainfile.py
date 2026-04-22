import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pymysql
from flask import Flask, render_template, request, redirect, session
import numpy as np
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from numpy.linalg import norm

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= DB =================
def get_db():
    return pymysql.connect(
        host="localhost",
        user="root",
        password="",
        db="parkinson_disease",
        cursorclass=pymysql.cursors.DictCursor
    )

# ================= MODEL =================
base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224,224,3))
model = Model(inputs=base_model.input, outputs=base_model.output)

# ================= FEATURE =================
def extract_features(img_path):
    img = Image.open(img_path).convert('RGB').resize((224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    features = model.predict(img_array)
    return features.flatten()

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (norm(v1) * norm(v2))

def save_to_db(filename, features, disease="Parkinson"):
    conn = get_db()
    cursor = conn.cursor()

    feature_str = ",".join(map(str, features))
    cursor.execute(
        "INSERT INTO images (filename, feature_vector, disease_name) VALUES (%s,%s,%s)",
        (filename, feature_str, disease)
    )

    conn.commit()
    cursor.close()
    conn.close()

def find_match(input_features, threshold=0.90):
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT feature_vector, disease_name FROM images")
    rows = cursor.fetchall()

    best_score = 0
    best_match = None

    for row in rows:
        db_features = np.array([float(x) for x in row['feature_vector'].split(',')])
        score = cosine_similarity(input_features, db_features)

        if score > best_score:
            best_score = score
            best_match = row['disease_name']

    cursor.close()
    conn.close()

    if best_score >= threshold:
        return f"Disease Detected: {best_match} ({best_score:.2f})"
    return "No matching disease detected"

# ================= AUTH =================
@app.route('/')
def index():
    return render_template('login.html')

@app.route('/show', methods=['POST'])
def show():
    username = request.form['username']
    password = request.form['password']

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM register WHERE uname=%s AND password=%s", (username, password))
    user = cursor.fetchone()
    cursor.close()
    conn.close()

    if user:
        session['user'] = username
        return redirect('/home')
    return "Invalid Username or Password"

@app.route('/home')
def home():
    if 'user' in session:
        return render_template('home.html')
    return redirect('/')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/')

# ================= PATIENT =================
@app.route('/patients')
def patients():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients")
    data = cursor.fetchall()
    cursor.close()
    conn.close()
    return render_template('patients.html', patients=data)

@app.route('/addpatient')
def addpatient():
    return render_template('addpatient.html')

@app.route('/submitpatient', methods=['POST'])
def submitpatient():
    data = request.form

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO patients (username,email,disease,age,weight,phone) VALUES (%s,%s,%s,%s,%s,%s)",
        (data['username'], data['email'], data['disease'], data['age'], data['wt'], data['phoneCode'] + data['phone'])
    )

    conn.commit()
    cursor.close()
    conn.close()

    return redirect('/patients')

# ================= TRAIN =================
@app.route('/train')
def train():
    return render_template('traincancer.html')   # ✅ FIXED NAME

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']

    if file.filename == '':
        return render_template('traincancer.html', result="No file selected")

    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    features = extract_features(path)
    save_to_db(file.filename, features)

    return render_template('traincancer.html', result="Image trained successfully")

# ================= DETECTION =================
@app.route('/match')
def match():
    return render_template('detection.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    if file.filename == '':
        return render_template('detection.html', result="No file selected")

    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    features = extract_features(path)
    result = find_match(features)

    return render_template('detection.html', result=result)

# ================= VIEW DATA =================
@app.route('/viewdata')
def viewdata():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM images")
    data = cursor.fetchall()
    cursor.close()
    conn.close()

    return render_template('viewdata.html', data=data)

# ================= RUN =================
if __name__ == '__main__':
    app.run(debug=True)