from flask import Flask, render_template, request, jsonify
import pickle, os, base64, numpy as np, cv2, re

app = Flask(__name__)
MODEL_PATH = "model/sentiment_model.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH): return None
    with open(MODEL_PATH,"rb") as f: return pickle.load(f)

model = load_model()

# ========== TEXT ==========
def analyze_text(text):
    if model is None: return {"error":"Model not found. Run train_model.py first."}
    clean = re.sub(r'[^a-z\s]','',text.lower()).strip()
    if not clean: return {"error":"Please enter some text."}
    pred = model.predict([clean])[0]
    proba = model.predict_proba([clean])[0]
    classes = model.classes_
    scores = {cls: round(float(p)*100,1) for cls,p in zip(classes,proba)}
    info = {
        "Depression Risk":  {"color":"#e74c3c","emoji":"😔","advice":"Text shows signs of depression. Please reach out to a mental health professional. iCall: 9152987821","level":"High Risk"},
        "Anxiety / Stress": {"color":"#f39c12","emoji":"😟","advice":"Text indicates stress/anxiety. Try relaxation, meditation, or speak to a counselor.","level":"Moderate Risk"},
        "Positive / Healthy":{"color":"#2ecc71","emoji":"😊","advice":"Text appears positive and healthy! Keep maintaining good mental wellness habits.","level":"Low Risk"},
    }.get(pred, {"color":"#7c6ff7","emoji":"🙂","advice":"Analysis complete.","level":"Low Risk"})
    return {"prediction":pred,"level":info["level"],"color":info["color"],"emoji":info["emoji"],"advice":info["advice"],"scores":scores}

# ========== FACE ==========
def analyze_face(image_data):
    try:
        if ',' in image_data: image_data = image_data.split(',')[1]
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None: return {"error":"Could not read image"}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80))
        if len(faces) == 0:
            return {"face_detected":False,"message":"No face detected. Camera ke saamne seedha dekho."}

        x,y,w,h = faces[0]
        face_roi  = gray[y:y+h, x:x+w]
        eyes      = eye_cascade.detectMultiScale(face_roi, 1.05, 3)
        eye_count = len(eyes)

        brightness = float(np.mean(face_roi))
        variance   = float(np.var(face_roi))

        score = 0
        if eye_count >= 2:   score -= 2
        elif eye_count == 1: score += 0
        else:                score += 1

        if brightness >= 90 and brightness <= 180:
            score -= 1
        elif brightness < 70:
            score += 2
        elif brightness < 90:
            score += 1

        if variance >= 800:    score -= 1
        elif variance < 400:   score += 2
        elif variance < 600:   score += 1

        if score >= 3:
            emotion, emoji, face_level, face_color = "Fatigued / Low Mood",   "😔", "High Risk",     "#e74c3c"
            face_advice = "Facial analysis suggests fatigue or low mood. This may indicate stress or depression."
        elif score >= 1:
            emotion, emoji, face_level, face_color = "Stressed / Anxious",    "😟", "Moderate Risk", "#f39c12"
            face_advice = "Expression indicates possible stress or anxiety. Take a break, drink water, relax."
        else:
            emotion, emoji, face_level, face_color = "Calm / Happy",          "😊", "Low Risk",      "#2ecc71"
            face_advice = "You look calm and positive! Great mental state detected. Keep it up!"

        return {
            "face_detected": True,
            "face_count": len(faces),
            "eye_count": eye_count,
            "brightness": round(brightness,1),
            "variance": round(variance,1),
            "emotion": emotion,
            "emotion_emoji": emoji,
            "face_level": face_level,
            "face_color": face_color,
            "face_advice": face_advice,
        }
    except Exception as e:
        return {"error": f"Face analysis error: {str(e)}"}

# ========== COMBINED ==========
def combine_results(tr, fr, vr=None):
    order = {"High Risk":3,"Moderate Risk":2,"Low Risk":1}
    t_risk = order.get(tr.get("level","Low Risk"),1)
    f_risk = order.get(fr.get("face_level","Low Risk"),1)
    v_risk = order.get(vr.get("level","Low Risk"),1) if vr else 1
    combined = max(t_risk, f_risk, v_risk)
    label = {3:"High Risk",2:"Moderate Risk",1:"Low Risk"}[combined]
    color = {3:"#e74c3c",2:"#f39c12",1:"#2ecc71"}[combined]
    advice = {
        "High Risk":    "⚠️ HIGH RISK detected. Please immediately consult a mental health professional. iCall: 9152987821 | Vandrevala Foundation: 1860-2662-345",
        "Moderate Risk":"⚡ Moderate risk detected. Consider speaking to a counselor, practicing mindfulness, and talking to trusted people.",
        "Low Risk":     "✅ You appear to be in good mental health! Keep practicing self-care, exercise, and positive thinking.",
    }[label]
    return {"combined_level":label,"combined_color":color,"combined_advice":advice}

# ========== ROUTES ==========
@app.route('/')
def index():
    return render_template('index.html', model_ready=os.path.exists(MODEL_PATH))

@app.route('/predict_text', methods=['POST'])
def predict_text():
    d = request.get_json()
    return jsonify(analyze_text(d.get('text','').strip()))

@app.route('/predict_face', methods=['POST'])
def predict_face():
    d = request.get_json()
    return jsonify(analyze_face(d.get('image','')))

@app.route('/predict_combined', methods=['POST'])
def predict_combined():
    d = request.get_json()
    tr = analyze_text(d.get('text','').strip())
    fr = analyze_face(d.get('image','')) if d.get('image') else {"face_level":"Low Risk","face_detected":False}
    vr = analyze_text(d.get('voice_text','').strip()) if d.get('voice_text') else None
    return jsonify({"text_result":tr,"face_result":fr,"voice_result":vr,"combined":combine_results(tr,fr,vr)})

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print("Training model..."); os.system("python train_model.py"); model = load_model()
    print("\n" + "="*50)
    print("🧠  MindSync AI - Mental Health Detection System")
    print("🌐  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))