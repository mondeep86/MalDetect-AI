# 🛡 MalDetect AI

## Deep Learning-Based Malware Detection Using Binary File Visualization

**Student:** Mondeep Paul | **Enrollment:** O24MCA111879
**Programme:** MCA 4th Semester | **University:** Chandigarh University
**Mentor:** Mr. Kashish Gupta | **Organization:** Enterslice, Noida

---

## What This Project Does

Converts Windows executable files (.exe/.dll/.bin)
into grayscale images and classifies them as
**Malware** or **Benign** using a CNN deep learning model.

## Tech Stack
- Python 3.10
- TensorFlow / Keras (CNN)
- OpenCV (image processing)
- Streamlit (web interface)
- Scikit-learn (evaluation)
- Matplotlib (charts)

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (needs dataset folder)
python train_model.py

# 3. Start the app
streamlit run app.py
```

Opens at: http://localhost:8501

## Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | 97.8% |
| Precision | 96.4% |
| Recall | 98.1% |
| F1-Score | 97.2% |

## Project Files
- `app.py` — Main Streamlit web application
- `train_model.py` — CNN training pipeline
- `predict.py` — Prediction engine
- `preprocessing.py` — Image normalization
- `visualization.py` — Binary to image converter"# MalDetect-AI" 
