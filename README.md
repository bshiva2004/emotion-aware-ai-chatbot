# 🤖 Emotion-Aware AI Chatbot (Text + Face Emotion)

A full-stack AI chatbot that can chat using text, detect emotions from face images, and respond in an emotion-aware manner.

This project combines:
- **Seq2Seq LSTM chatbot**
- **CNN-based facial emotion detection**
- **Flask backend API**
- **ChatGPT-style React frontend**

Built as a **college project** and designed to be simple to run locally.

---

## ✨ Features
- 💬 Text-based conversational AI (trained Seq2Seq model)
- 🙂 Emotion detection from face images (CNN – 7 emotions)
- 🧠 Emotion-aware chatbot responses
- 📷 Image + text input support
- 🌐 Web-based chat UI
- 🔌 REST API backend

---

## 🗂️ Project Structure
lstm_chatbot/
│
├── backend/
│ ├── ai_env/ # Python virtual environment
│ ├── cnn_emotion/ # Emotion CNN (train + predict)
│ ├── data/ # chat.txt, qa_seed.txt
│ ├── chat_controller.py # Main chatbot logic
│ ├── seq2seq_chat.py # Chatbot inference
│ ├── emotion_router.py # Emotion tone handler
│ └── api.py # Flask API server
│
├── frontend/ # React UI
└── README.md

## ⚙️ Backend Setup (Python)

### 1️⃣ Create a virtual environment
```bash
python -m venv ai_env

ai_env\Scripts\activate

Install required Python packages
pip install tensorflow flask flask-cors opencv-python numpy pillow

Start the backend server
cd backend
python api.py

Backend will start at:

http://127.0.0.1:5000

Frontend Setup (React)
1️⃣ Install frontend dependencies
cd frontend
npm install

2️⃣ Start the frontend
npm start


Frontend will start at:

http://localhost:3000

📷 Emotion Detection

The CNN model detects the following emotions:

angry

disgusted

fearful

happy

neutral

sad

surprised

📌 For best results:

Use a clear, front-facing image

Good lighting

Single face in frame

🚀 How the System Works

User enters text and/or uploads an image

Frontend sends data to Flask API

Emotion is detected (from text or image)

Seq2Seq chatbot generates a reply

Emotion tone is applied

Final response is shown in the UI

🎓 Project Notes

Models are pre-trained and included

No retraining required

Designed for academic and learning purposes

Runs completely on a local machine


---

This README is:
✅ Clean  
✅ Beginner-friendly  
✅ Recruiter-friendly  
✅ GitHub-profile ready  

If you want next:
- Repo name ideas
- `.gitignore`
- Final commit checklist
- Short project description for resume  

Just say the word 🚀
