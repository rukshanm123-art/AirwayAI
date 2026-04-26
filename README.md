# AirwayAI

A Django web application for medical prediction and patient management. It supports lung cancer detection from CT-scan images using an EfficientNet deep-learning model, as well as heart disease and general health predictions using classical machine learning.

---

## Features

- **Lung Cancer Detection** — Upload a CT-scan image and receive a Benign / Malignant / Normal classification with a confidence score
- **Heart Disease Prediction** — Enter patient vitals to predict heart disease risk using GradientBoosting
- **General Health Prediction** — Select symptoms to predict probable diseases using an ensemble of SVM, Naive Bayes, and Random Forest classifiers
- **Patient & Doctor Management** — Admin panel to manage users, approve doctors, and view prediction history
- **Blood Donation** — Search for donors, submit donation details, and manage blood requests
- **Feedback System** — Patients and doctors can submit feedback to admins

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Framework | Django 4.1 |
| Deep Learning | TensorFlow 2.4, EfficientNet |
| Machine Learning | scikit-learn 1.1 |
| Computer Vision | OpenCV 4.6 |
| Data | pandas, numpy, scipy |
| Config | python-decouple |

---

## Prerequisites

- Python 3.8
- pip

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/rukshanm123-art/AirwayAI.git
cd AirwayAI

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and set SECRET_KEY, DEBUG, ALLOWED_HOSTS

# 5. Place the model weights
# Download best.h5 and put it at:
#   lungs_app/lung_cancer_prediction/best.h5
# (file is ~125 MB, stored separately from the repo)

# 6. Apply database migrations
python manage.py migrate

# 7. Create a superuser (admin account)
python manage.py createsuperuser

# 8. Run the development server
python manage.py runserver
```

Open http://127.0.0.1:8000 in your browser.

---

## Admin Setup

After running the server, log in at `/admin/` and upload the required health datasets under **Health Datasets**:

| ID | Name | Purpose |
|----|------|---------|
| 1 | test_dataset | General health test data |
| 2 | training_dataset | General health training data |
| 3 | heart_dataset | Heart disease training data |

---

## Project Structure

```
AirwayAI/
├── LungsCancerPrediction/
│   ├── settings.py         Django settings (uses python-decouple)
│   ├── urls.py             URL routing
│   └── wsgi.py
├── lungs_app/
│   ├── models.py           Patient, Doctor, Search_Data, Feedback, Blood_Donation
│   ├── views.py            All view logic
│   ├── forms.py            DoctorForm
│   ├── templates/          HTML templates
│   └── lung_cancer_prediction/
│       └── pred.py         EfficientNet inference pipeline
│   └── lung_cancer_prediction/
│       ├── pred.py         EfficientNet inference pipeline
│       └── best.h5         (not tracked — ~125 MB, download separately)
├── .env.example            Environment variable template
├── manage.py
└── requirements.txt
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SECRET_KEY` | `change-me-in-production` | Django secret key |
| `DEBUG` | `False` | Enable debug mode |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost` | Comma-separated allowed hosts |

---

## License

MIT
