# 🎓 Student Exam Performance Predictor

A Streamlit ML web app that predicts student math scores based on personal and academic factors.

## 📁 Project Structure
```
student_performance/
├── app.py               # Main Streamlit app
├── train_model.py       # Train & save the ML model
├── model.pkl            # Saved Linear Regression model
├── encoders.pkl         # Label encoders for categorical features
├── columns.pkl          # Feature column order
├── metrics.pkl          # Model evaluation metrics
├── data/
│   └── students.csv     # Generated dataset (1000 students)
├── requirements.txt     # Python dependencies
└── README.md
```

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Launch the app
```bash
streamlit run app.py
```

## 📊 App Pages
| Page | Description |
|------|-------------|
| 🏠 Home | Summary stats & welcome |
| 📊 Data Overview | Dataset table, statistics, missing values |
| 📈 Visualizations | Charts: distributions, gender, test prep, parental education |
| 🤖 Predict Score | Fill a form → predict math score |
| 📋 Model Info | R², MAE, feature coefficients |

## 🤖 Model
- **Algorithm:** Linear Regression
- **Target:** Math Score (0–100)
- **Features:** Gender, Race/Ethnicity, Parental Education, Lunch Type, Test Prep, Reading Score, Writing Score
- **Split:** 80% train / 20% test
