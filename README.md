# 🧠 Mental Health Detection System
## AI-Based Sentiment Analysis + Face Detection

**B.Tech Final Year Project | United Institute of Technology, Prayagraj**
**Supervisor: Prachi Singh | 2025-26**

---

## 📁 Project Structure

```
mental_health_project/
├── app.py              ← Main Flask Web Application
├── train_model.py      ← Run this ONCE to train AI model
├── requirements.txt    ← All Python libraries needed
├── model/
│   └── sentiment_model.pkl   ← Trained model (auto-created)
└── templates/
    └── index.html      ← Beautiful Web UI
```

---

## 🚀 Step-by-Step Setup (VS Code mein kaise chalayein)

### STEP 1 — Python Install karo
https://python.org/downloads se Python 3.10 ya 3.11 install karo.
Install ke time **"Add to PATH"** checkbox zaroor tick karo.

---

### STEP 2 — VS Code Install karo
https://code.visualstudio.com se VS Code install karo.

---

### STEP 3 — Project Folder VS Code mein kholo
1. VS Code open karo
2. File → Open Folder → `mental_health_project` folder select karo
3. Ya Terminal mein: `code mental_health_project`

---

### STEP 4 — Terminal kholo VS Code mein
Press: **Ctrl + ` (backtick)**
Ya: Terminal menu → New Terminal

---

### STEP 5 — Libraries Install karo
Terminal mein yeh command type karo:
```
pip install flask scikit-learn numpy opencv-python nltk pandas
```
Wait karo jab tak sab install ho jaye (2-3 minutes).

---

### STEP 6 — AI Model Train karo (SIRF EK BAAR)
```
python train_model.py
```
Yeh ek `model/sentiment_model.pkl` file banayega.
Output mein "Model saved" dikhega — matlab ready hai.

---

### STEP 7 — App Run karo
```
python app.py
```
Terminal mein dikhega:
```
🧠 Mental Health Detection System
🌐 Open your browser: http://127.0.0.1:5000
```

---

### STEP 8 — Browser mein kholo
Browser mein jaao aur type karo:
```
http://127.0.0.1:5000
```

---

## ✅ Features

| Feature | Description |
|---------|-------------|
| 📝 Text Analysis | Type text → AI predict karta hai mental health |
| 📸 Face Analysis | Webcam se face read karke emotion detect |
| 🔗 Combined Mode | Text + Face dono milake final prediction |

---

## 🎯 Presentation ke liye kya karna hai

1. Laptop mein browser kholo: `http://127.0.0.1:5000`
2. **Tab 1 (Text):** Koi sad text type karo → result dikhao
3. **Tab 2 (Face):** Camera start karo → capture karo → result dikhao
4. **Tab 3 (Combined):** Dono ek saath → final report dikhao

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `pip not found` | Python ko PATH mein add karo |
| `ModuleNotFoundError` | `pip install flask scikit-learn numpy opencv-python` |
| Camera not working | Browser mein camera permission allow karo |
| Port already in use | `python app.py --port 5001` |

---

## 📞 Mental Health Resources (India)
- iCall: **9152987821**
- Vandrevala Foundation: **1860-2662-345**
- NIMHANS: **080-46110007**
