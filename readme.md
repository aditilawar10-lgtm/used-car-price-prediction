# 🚘 AutoValue – Used Car Price Prediction

AutoValue is a machine learning-powered web application that estimates the resale price of used cars based on their specifications.

It uses a Random Forest Regression model to generate price predictions through a FastAPI backend, provides an interactive Streamlit frontend, and stores prediction history in a Supabase PostgreSQL database.

The application is containerized using Docker and Docker Compose.

---

## ✨ Features

- **Used Car Price Prediction:** Estimate resale prices based on vehicle specifications.
- **Machine Learning:** Random Forest Regression model with preprocessing pipeline.
- **Interactive Dashboard:** User-friendly Streamlit interface.
- **REST API:** FastAPI backend for prediction services.
- **Prediction History:** Store and retrieve previous predictions using Supabase.
- **Model Performance:** View model evaluation metrics.
- **Docker Support:** Run the frontend and backend using Docker Compose.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | Supabase PostgreSQL |
| API Testing | FastAPI Swagger UI |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |

---

## 🏗️ System Architecture

```text
              USER
                |
                v
        STREAMLIT FRONTEND
                |
                v
          FASTAPI BACKEND
                |
                v
       DATA PREPROCESSING
                |
                v
       RANDOM FOREST MODEL
                |
                v
       PREDICTED CAR PRICE
                |
          +-----+-----+
          |           |
          v           v
       FRONTEND    SUPABASE
       DISPLAY     DATABASE
                       |
                       v
                PREDICTION HISTORY
```

---

## 🤖 Machine Learning Model

AutoValue uses a **Random Forest Regressor** to predict used car prices.

### Data Preprocessing

- Handled missing values.
- Removed duplicate records.
- Performed categorical encoding using One-Hot Encoding.
- Applied numerical imputation using median values.
- Engineered features such as car age and torque in Nm.
- Built a Scikit-learn preprocessing and prediction pipeline.

### Model Evaluation

The trained model achieved the following results on the test dataset:

| Metric | Result |
|---|---:|
| R² Score | 0.9159 |
| Mean Absolute Error (MAE) | ₹76,851.70 |
| Root Mean Squared Error (RMSE) | ₹137,328.65 |

### Cross-Validation

Five-fold cross-validation results:

| Metric | Average Result |
|---|---:|
| R² Score | 0.9023 |
| MAE | ₹78,218.63 |
| RMSE | ₹163,092.23 |

---

## 🗄️ Database

AutoValue uses Supabase PostgreSQL to store prediction history.

The `prediction_history` table stores:
- Prediction ID
- Creation timestamp
- Vehicle specifications
- Predicted price

The backend communicates with Supabase to insert and retrieve prediction records.

---

## 🔌 API Endpoints

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API root, if configured |
| POST | `/predict` | Predict used car price |
| GET | `/history` | Retrieve prediction history |
| GET | `/docs` | Interactive API documentation |

---

## 📂 Project Structure

```text
USED-CAR-PRICE-PREDICTION/
├── data/
│   ├── raw/
│   │   └── Car details v3.csv
│   └── processed/
│       └── cleaned_car_data.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_training.ipynb
├── src/
│   ├── main.py
│   └── best_car_price_model.pkl
├── frontend/
│   └── app.py
├── compare_model.py
├── cross_validation.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/aditilawar10-lgtm/used-car-price-prediction.git

cd used-car-price-prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_service_key
```

Use your own Supabase credentials. Never commit the `.env` file or expose the service key.

### 5. Start the backend

```bash
python -m uvicorn src.main:app --reload --port 800
## Application Screenshots

### Home & Price Prediction
![Home Page](screenshots/home-1.png)
![Price Prediction Page](screenshots/home-2.png)

### Prediction History
![Prediction History](screenshots/prediction-history.png)

### Model Performance
![Model Performance 1](screenshots/model-performance-1.png)
![Model Performance 2](screenshots/model-performance-2.png)
![Model Performance 3](screenshots/model-performance-3.png)

### Live Demo
<p>
  🚀 <strong>Live Application:</strong>
  <a href="https://natural-youthfulness-production-c838e80c.up.railway.app" target="_blank">Open AutoValue</a>
</p>

<p>
  📘 <strong>API Documentation:</strong>
  <a href="https://used-car-price-prediction-production-7297cb02.up.railway.app/docs" target="_blank">Explore FastAPI Docs</a>
</p>