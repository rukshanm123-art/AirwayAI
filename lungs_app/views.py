import os
import logging
import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mode
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.http import HttpResponseRedirect
from django.shortcuts import render, redirect

from .forms import DoctorForm
from .models import (
    Patient, Doctor, Admin_Helath_CSV, Search_Data,
    Feedback, Blood_Donation, GeneralHealthProblem,
)
from .lung_cancer_prediction.pred import startloadmodel

logger = logging.getLogger('lungs_app')

sns.set_style('darkgrid')

ALLOWED_IMAGE_EXTENSIONS = getattr(settings, 'ALLOWED_IMAGE_EXTENSIONS', ['.jpg', '.jpeg', '.png'])
MAX_UPLOAD_SIZE_MB = getattr(settings, 'MAX_UPLOAD_SIZE_MB', 10)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_user_role(user):
    """Return (role, profile) for a logged-in user."""
    try:
        return 'patient', Patient.objects.get(user=user)
    except Patient.DoesNotExist:
        pass
    try:
        return 'doctor', Doctor.objects.get(user=user)
    except Doctor.DoesNotExist:
        pass
    return 'admin', None


def _parse_heart_post(post):
    """Safely extract heart-disease feature values from POST data."""
    fields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
              'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    result = []
    for field in fields:
        val = post.get(field, '0')
        if field == 'sex':
            result.append(0 if val.strip().lower() in ('male', 'm') else 1)
        else:
            try:
                result.append(float(val))
            except ValueError:
                result.append(0.0)
    return result


# ── Public views ──────────────────────────────────────────────────────────────

def Home(request):
    return render(request, 'carousel.html')


def About(request):
    return render(request, 'about.html')


def Contact(request):
    return render(request, 'contact.html')


def Gallery(request):
    return render(request, 'gallery.html')


# ── Auth views ────────────────────────────────────────────────────────────────

def Login_User(request):
    error = ''
    if request.method == 'POST':
        u = request.POST.get('uname', '')
        p = request.POST.get('pwd', '')
        user = authenticate(username=u, password=p)
        if user is not None:
            role, profile = _get_user_role(user)
            if role == 'patient':
                login(request, user)
                error = 'pat1'
            elif role == 'doctor' and profile.is_authorised:
                login(request, user)
                error = 'pat2'
            else:
                error = 'notmember'
        else:
            error = 'not'
    return render(request, 'login.html', {'error': error})


def Login_admin(request):
    error = ''
    if request.method == 'POST':
        u = request.POST.get('uname', '')
        p = request.POST.get('pwd', '')
        user = authenticate(username=u, password=p)
        if user is not None and user.is_staff:
            login(request, user)
            error = 'pat'
        else:
            error = 'not'
    return render(request, 'admin_login.html', {'error': error})


def Signup_User(request):
    error = ''
    if request.method == 'POST':
        f = request.POST.get('fname', '')
        l = request.POST.get('lname', '')
        u = request.POST.get('uname', '')
        e = request.POST.get('email', '')
        p = request.POST.get('pwd', '')
        d = request.POST.get('dob', '')
        con = request.POST.get('contact', '')
        add = request.POST.get('add', '')
        role = request.POST.get('type', 'Patient')
        im = request.FILES.get('image')

        if User.objects.filter(username=u).exists():
            error = 'exists'
        else:
            try:
                user = User.objects.create_user(
                    username=u, password=p, email=e,
                    first_name=f, last_name=l,
                )
                if role == 'Patient':
                    Patient.objects.create(user=user, contact=con, address=add, image=im, dob=d or None)
                else:
                    Doctor.objects.create(user=user, contact=con, address=add, image=im, dob=d or None, status=2)
                error = 'create'
            except Exception as exc:
                logger.error('Signup failed for %s: %s', u, exc)
                error = 'error'
    return render(request, 'register.html', {'error': error})


def Logout(request):
    logout(request)
    return redirect('home')


@login_required(login_url='login')
def Change_Password(request):
    role, profile = _get_user_role(request.user)
    error = 'pat' if role == 'patient' else ''
    terror = ''
    if request.method == 'POST':
        n = request.POST.get('pwd1', '')
        c = request.POST.get('pwd2', '')
        if c == n and n:
            request.user.set_password(n)
            request.user.save()
            terror = 'yes'
        else:
            terror = 'not'
    return render(request, 'change_password.html', {'error': error, 'terror': terror, 'data': profile})


# ── Dashboards ────────────────────────────────────────────────────────────────

def Admin_Home(request):
    d = {
        'dis': Search_Data.objects.count(),
        'pat': Patient.objects.count(),
        'doc': Doctor.objects.count(),
        'feed': Feedback.objects.count(),
    }
    return render(request, 'admin_home.html', d)


@login_required(login_url='login')
def User_Home(request):
    return render(request, 'patient_home.html')


@login_required(login_url='login')
def Doctor_Home(request):
    return render(request, 'doctor_home.html')


# ── Doctor management ─────────────────────────────────────────────────────────

@login_required(login_url='login')
def View_Doctor(request):
    return render(request, 'view_doctor.html', {'doc': Doctor.objects.all()})


@login_required(login_url='login')
def add_doctor(request, pid=None):
    doctor = None
    if pid:
        try:
            doctor = Doctor.objects.get(id=pid)
        except Doctor.DoesNotExist:
            messages.error(request, 'Doctor not found.')
            return redirect('view_doctor')

    if request.method == 'POST':
        form = DoctorForm(request.POST, request.FILES, instance=doctor)
        if form.is_valid():
            new_doc = form.save(commit=False)
            new_doc.status = 1
            if not pid:
                user = User.objects.create_user(
                    password=request.POST.get('password', ''),
                    username=request.POST.get('username', ''),
                    first_name=request.POST.get('first_name', ''),
                    last_name=request.POST.get('last_name', ''),
                )
                new_doc.user = user
            new_doc.save()
            return redirect('view_doctor')
    else:
        form = DoctorForm(instance=doctor)
    return render(request, 'add_doctor.html', {'doctor': doctor, 'form': form})


@login_required(login_url='login')
def Edit_Doctor(request, pid):
    try:
        doc = Doctor.objects.get(id=pid)
    except Doctor.DoesNotExist:
        messages.error(request, 'Doctor not found.')
        return redirect('view_doctor')

    error = ''
    if request.method == 'POST':
        doc.user.first_name = request.POST.get('fname', doc.user.first_name)
        doc.user.last_name = request.POST.get('lname', doc.user.last_name)
        doc.user.email = request.POST.get('email', doc.user.email)
        doc.contact = request.POST.get('contact', doc.contact)
        doc.address = request.POST.get('add', doc.address)
        doc.category = request.POST.get('type', doc.category)
        if 'image' in request.FILES:
            doc.image = request.FILES['image']
        doc.user.save()
        doc.save()
        error = 'create'
    return render(request, 'edit_doctor.html', {'error': error, 'doc': doc})


@login_required(login_url='login')
def delete_doctor(request, pid):
    try:
        Doctor.objects.get(id=pid).delete()
    except Doctor.DoesNotExist:
        pass
    return redirect('view_doctor')


@login_required(login_url='login')
def assign_status(request, pid):
    try:
        doctor = Doctor.objects.get(id=pid)
    except Doctor.DoesNotExist:
        messages.error(request, 'Doctor not found.')
        return redirect('view_doctor')

    if doctor.status == 1:
        doctor.status = 2
        messages.success(request, 'Doctor approval has been withdrawn.')
    else:
        doctor.status = 1
        messages.success(request, 'Doctor has been approved.')
    doctor.save()
    return redirect('view_doctor')


# ── Patient management ────────────────────────────────────────────────────────

@login_required(login_url='login')
def View_Patient(request):
    return render(request, 'view_patient.html', {'patient': Patient.objects.all()})


@login_required(login_url='login')
def delete_patient(request, pid):
    try:
        Patient.objects.get(id=pid).delete()
    except Patient.DoesNotExist:
        pass
    return redirect('view_patient')


# ── Profile ───────────────────────────────────────────────────────────────────

@login_required(login_url='login')
def View_My_Detail(request):
    role, profile = _get_user_role(request.user)
    error = 'pat' if role == 'patient' else ''
    return render(request, 'profile_doctor.html', {'error': error, 'pro': profile})


@login_required(login_url='login')
def Edit_My_deatail(request):
    role, profile = _get_user_role(request.user)
    error = 'pat' if role == 'patient' else ''
    terror = ''
    if request.method == 'POST':
        profile.user.first_name = request.POST.get('fname', profile.user.first_name)
        profile.user.last_name = request.POST.get('lname', profile.user.last_name)
        profile.user.email = request.POST.get('email', profile.user.email)
        profile.contact = request.POST.get('contact', profile.contact)
        profile.address = request.POST.get('add', profile.address)
        if 'image' in request.FILES:
            profile.image = request.FILES['image']
        if role == 'doctor':
            profile.category = request.POST.get('type', profile.category)
        profile.user.save()
        profile.save()
        terror = 'create'
    return render(request, 'edit_profile.html', {'error': error, 'terror': terror, 'doc': profile})


# ── Feedback ──────────────────────────────────────────────────────────────────

@login_required(login_url='login')
def sent_feedback(request):
    terror = None
    if request.method == 'POST':
        username = request.POST.get('uname', '')
        message = request.POST.get('msg', '')
        try:
            user = User.objects.get(username=username)
            Feedback.objects.create(user=user, messages=message)
            terror = 'create'
        except User.DoesNotExist:
            messages.error(request, 'User not found.')
    return render(request, 'sent_feedback.html', {'terror': terror})


@login_required(login_url='login')
def View_Feedback(request):
    return render(request, 'view_feedback.html', {'dis': Feedback.objects.all()})


@login_required(login_url='login')
def delete_feedback(request, pid):
    try:
        Feedback.objects.get(id=pid).delete()
    except Feedback.DoesNotExist:
        pass
    return redirect('view_feedback')


# ── Prediction helpers ────────────────────────────────────────────────────────

def _predict_heart_disease(list_data):
    """Train a GradientBoosting model on the heart dataset and predict."""
    try:
        csv_record = Admin_Helath_CSV.objects.filter(name__icontains='heart').first()
        if csv_record is None:
            csv_record = Admin_Helath_CSV.objects.get(id=3)
    except Admin_Helath_CSV.DoesNotExist:
        raise ValueError('Heart disease dataset not configured in admin.')

    df = pd.read_csv(csv_record.csv_file)
    feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    X = df[feature_cols]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=0)

    model = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0, max_depth=1, random_state=0)
    model.fit(X_train, y_train)
    pred = model.predict([list_data])
    accuracy = model.score(X_test, y_test) * 100
    logger.info('Heart prediction: result=%s accuracy=%.2f%%', pred[0], accuracy)
    return accuracy, pred


# ── Prediction views ──────────────────────────────────────────────────────────

@login_required(login_url='login')
def add_heartdetail(request):
    if request.method == 'POST':
        list_data = _parse_heart_post(request.POST)
        try:
            accuracy, pred = _predict_heart_disease(list_data)
            patient = Patient.objects.get(user=request.user)
            Search_Data.objects.create(
                patient=patient,
                prediction_accuracy=round(accuracy, 2),
                result=str(pred[0]),
                values_list=str(list_data),
                predict_for='Heart Prediction',
            )
            return redirect('predict_desease', str(int(pred[0])), str(round(accuracy, 2)))
        except Exception as exc:
            logger.error('Heart prediction failed: %s', exc)
            messages.error(request, 'Prediction failed. Please try again.')
    return render(request, 'add_heartdetail.html')


@login_required(login_url='login')
def predict_desease(request, pred, accuracy):
    try:
        patient = Patient.objects.get(user=request.user)
        doctor = Doctor.objects.filter(address__icontains=patient.address)
    except Patient.DoesNotExist:
        doctor = Doctor.objects.none()
    return render(request, 'predict_disease.html', {'pred': pred, 'accuracy': accuracy, 'doctor': doctor})


@login_required(login_url='login')
def add_genralhealth(request):
    predictiondata = None
    deseaseli = []
    if request.method == 'POST':
        deseaseli = [k for k in request.POST if k != 'csrfmiddlewaretoken']
        try:
            csv_record = Admin_Helath_CSV.objects.filter(name__icontains='training').first()
            if csv_record is None:
                csv_record = Admin_Helath_CSV.objects.get(id=2)
            data = pd.read_csv(csv_record.csv_file).dropna(axis=1)

            encoder = LabelEncoder()
            data['prognosis'] = encoder.fit_transform(data['prognosis'])

            X = data.iloc[:, :-1]
            y = data.iloc[:, -1]

            symptoms = X.columns.values
            symptom_index = {
                ' '.join(w.capitalize() for w in v.split('_')): i
                for i, v in enumerate(symptoms)
            }
            data_dict = {'symptom_index': symptom_index, 'predictions_classes': encoder.classes_}

            final_svm = SVC()
            final_nb = GaussianNB()
            final_rf = RandomForestClassifier(random_state=18)
            final_svm.fit(X, y)
            final_nb.fit(X, y)
            final_rf.fit(X, y)

            test_csv = Admin_Helath_CSV.objects.filter(name__icontains='test').first()
            if test_csv is None:
                test_csv = Admin_Helath_CSV.objects.get(id=1)
            test_data = pd.read_csv(test_csv.csv_file).dropna(axis=1)
            test_X = test_data.iloc[:, :-1]
            test_Y = encoder.transform(test_data.iloc[:, -1])

            svm_preds = final_svm.predict(test_X)
            nb_preds = final_nb.predict(test_X)
            rf_preds = final_rf.predict(test_X)
            final_preds = [mode([i, j, k]).mode[0] for i, j, k in zip(svm_preds, nb_preds, rf_preds)]
            combined_accuracy = accuracy_score(test_Y, final_preds) * 100

            def predict_disease(symptoms_list):
                input_data = [0] * len(data_dict['symptom_index'])
                for symptom in symptoms_list:
                    idx = data_dict['symptom_index'].get(symptom)
                    if idx is not None:
                        input_data[idx] = 1
                input_arr = np.array(input_data).reshape(1, -1)
                rf_pred = data_dict['predictions_classes'][final_rf.predict(input_arr)[0]]
                nb_pred = data_dict['predictions_classes'][final_nb.predict(input_arr)[0]]
                svm_pred = data_dict['predictions_classes'][final_svm.predict(input_arr)[0]]
                final = mode([rf_pred, nb_pred, svm_pred]).mode[0]
                return {
                    'RandomForest': rf_pred,
                    'GaussianNB': nb_pred,
                    'SVC': svm_pred,
                    'Final Prediction': final,
                }

            predictiondata = predict_disease(deseaseli)
            patient = Patient.objects.get(user=request.user)
            Search_Data.objects.create(
                patient=patient,
                prediction_accuracy=round(combined_accuracy, 2),
                result=predictiondata['Final Prediction'],
                values_list=str(deseaseli),
                predict_for='General Health Prediction',
            )
        except Admin_Helath_CSV.DoesNotExist:
            messages.error(request, 'Health dataset not configured. Please contact admin.')
        except Exception as exc:
            logger.error('General health prediction failed: %s', exc)
            messages.error(request, 'Prediction failed. Please try again.')

    alldisease = [
        'Itching', 'Skin Rash', 'Nodal Skin Eruptions', 'Continuous Sneezing', 'Shivering',
        'Chills', 'Joint Pain', 'Stomach Pain', 'Acidity', 'Ulcers On Tongue', 'Muscle Wasting',
        'Vomiting', 'Burning Micturition', 'Spotting Urination', 'Fatigue', 'Weight Gain',
        'Anxiety', 'Cold Hands And Feets', 'Mood Swings', 'Weight Loss', 'Restlessness',
        'Lethargy', 'Patches In Throat', 'Irregular Sugar Level', 'Cough', 'High Fever',
        'Sunken Eyes', 'Breathlessness', 'Sweating', 'Dehydration', 'Indigestion', 'Headache',
        'Yellowish Skin', 'Dark Urine', 'Nausea', 'Loss Of Appetite', 'Pain Behind The Eyes',
        'Back Pain', 'Constipation', 'Abdominal Pain', 'Diarrhoea', 'Mild Fever', 'Yellow Urine',
        'Yellowing Of Eyes', 'Acute Liver Failure', 'Fluid Overload', 'Swelling Of Stomach',
        'Swelled Lymph Nodes', 'Malaise', 'Blurred And Distorted Vision', 'Phlegm',
        'Throat Irritation', 'Redness Of Eyes', 'Sinus Pressure', 'Runny Nose', 'Congestion',
        'Chest Pain', 'Weakness In Limbs', 'Fast Heart Rate', 'Pain During Bowel Movements',
        'Pain In Anal Region', 'Bloody Stool', 'Irritation In Anus', 'Neck Pain', 'Dizziness',
        'Cramps', 'Bruising', 'Obesity', 'Swollen Legs', 'Swollen Blood Vessels',
        'Puffy Face And Eyes', 'Enlarged Thyroid', 'Brittle Nails', 'Swollen Extremeties',
        'Excessive Hunger', 'Extra Marital Contacts', 'Drying And Tingling Lips', 'Slurred Speech',
        'Knee Pain', 'Hip Joint Pain', 'Muscle Weakness', 'Stiff Neck', 'Swelling Joints',
        'Movement Stiffness', 'Spinning Movements', 'Loss Of Balance', 'Unsteadiness',
        'Weakness Of One Body Side', 'Loss Of Smell', 'Bladder Discomfort',
        'Continuous Feel Of Urine', 'Passage Of Gases', 'Internal Itching', 'Toxic Look (Typhos)',
        'Depression', 'Irritability', 'Muscle Pain', 'Altered Sensorium', 'Red Spots Over Body',
        'Belly Pain', 'Abnormal Menstruation', 'Dischromic Patches', 'Watering From Eyes',
        'Increased Appetite', 'Polyuria', 'Family History', 'Mucoid Sputum', 'Rusty Sputum',
        'Lack Of Concentration', 'Visual Disturbances', 'Receiving Blood Transfusion',
        'Receiving Unsterile Injections', 'Coma', 'Stomach Bleeding', 'Distention Of Abdomen',
        'History Of Alcohol Consumption', 'Blood In Sputum', 'Prominent Veins On Calf',
        'Palpitations', 'Painful Walking', 'Pus Filled Pimples', 'Blackheads', 'Scurring',
        'Skin Peeling', 'Silver Like Dusting', 'Small Dents In Nails', 'Inflammatory Nails',
        'Blister', 'Red Sore Around Nose', 'Yellow Crust Ooze',
    ]
    return render(request, 'add_genralhealth.html', {'alldisease': alldisease, 'predictiondata': predictiondata})


@login_required(login_url='login')
def add_lungs_pred(request):
    data = None
    clas_name = None
    doctor = None
    if request.method == 'POST':
        uploaded = request.FILES.get('file')
        if not uploaded:
            messages.error(request, 'Please select a file.')
            return render(request, 'add_lungs_pred.html', {})

        ext = os.path.splitext(uploaded.name)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            messages.error(request, f'Invalid file type. Allowed: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}')
            return render(request, 'add_lungs_pred.html', {})

        if uploaded.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            messages.error(request, f'File too large. Maximum size is {MAX_UPLOAD_SIZE_MB} MB.')
            return render(request, 'add_lungs_pred.html', {})

        try:
            fileloc = os.path.join(settings.MEDIA_ROOT, 'training')
            os.makedirs(fileloc, exist_ok=True)
            fs = FileSystemStorage(location=fileloc)
            saved_name = fs.save(uploaded.name, uploaded)
            file_path = os.path.join(fileloc, saved_name)

            accuracy, output, clas_name = startloadmodel(file_path)
            logger.info('Lungs prediction: class=%s accuracy=%s', clas_name, accuracy)

            patient = Patient.objects.get(user=request.user)
            data = Search_Data.objects.create(
                patient=patient,
                prediction_accuracy=accuracy,
                result=clas_name,
                predict_for='Lungs Cancer Prediction',
                uploaded=os.path.join('training', saved_name),
                output=output,
            )
            doctor = Doctor.objects.filter(address__icontains=patient.address)
        except Patient.DoesNotExist:
            messages.error(request, 'Patient profile not found.')
        except Exception as exc:
            logger.error('Lungs prediction failed: %s', exc)
            messages.error(request, 'Prediction failed. Please try again.')

    return render(request, 'add_lungs_pred.html', {'data': data, 'clas_name': clas_name, 'doctor': doctor})


# ── Search / history ──────────────────────────────────────────────────────────

@login_required(login_url='login')
def view_search_pat(request):
    role, profile = _get_user_role(request.user)
    if role == 'doctor':
        data = Search_Data.objects.filter(patient__address__icontains=profile.address).order_by('-id')
    elif role == 'patient':
        data = Search_Data.objects.filter(patient=profile).order_by('-id')
    else:
        data = Search_Data.objects.all().order_by('-id')
    return render(request, 'view_search_pat.html', {'data': data})


@login_required(login_url='login')
def delete_searched(request, pid):
    try:
        Search_Data.objects.get(id=pid).delete()
    except Search_Data.DoesNotExist:
        pass
    return redirect('view_search_pat')


@login_required(login_url='login')
def detail_searched(request, pid):
    try:
        data = Search_Data.objects.get(id=pid)
    except Search_Data.DoesNotExist:
        messages.error(request, 'Record not found.')
        return redirect('view_search_pat')
    return render(request, 'detail_searched.html', {'pro': data})


# ── Blood donation ────────────────────────────────────────────────────────────

@login_required(login_url='login')
def search_blood(request):
    data = Blood_Donation.objects.filter(status='Approved')
    if request.method == 'POST':
        bg = request.POST.get('bg', '')
        place = request.POST.get('place', '')
        try:
            patient = Patient.objects.get(user=request.user)
            Blood_Donation.objects.create(
                blood_group=bg, user=patient,
                purpose='Request for Blood', status='Pending', place=place,
            )
            messages.success(request, 'Blood request submitted successfully.')
        except Patient.DoesNotExist:
            messages.error(request, 'Patient profile not found.')
        return redirect('search_blood')
    return render(request, 'search_blood.html', {'data': data})


@login_required(login_url='login')
def donate_blood(request):
    if request.method == 'POST':
        bg = request.POST.get('bg', '')
        place = request.POST.get('place', '')
        try:
            patient = Patient.objects.get(user=request.user)
            Blood_Donation.objects.create(
                blood_group=bg, user=patient,
                purpose='Blood Donor', status='Pending', place=place,
            )
            messages.success(request, 'Donation details added successfully.')
        except Patient.DoesNotExist:
            messages.error(request, 'Patient profile not found.')
        return redirect('donate_blood')
    return render(request, 'donate_blood.html')


@login_required(login_url='login')
def request_blood(request):
    status_filter = request.GET.get('action', '')
    data = Blood_Donation.objects.filter(purpose='Request for Blood')
    if status_filter:
        data = data.filter(status=status_filter)
    return render(request, 'request_blood.html', {'data': data})


@login_required(login_url='login')
def donator_blood(request):
    status_filter = request.GET.get('action', '')
    data = Blood_Donation.objects.filter(purpose='Blood Donor')
    if status_filter:
        data = data.filter(status=status_filter)
    return render(request, 'donator_blood.html', {'data': data})


@login_required(login_url='login')
def change_status(request, pid):
    try:
        record = Blood_Donation.objects.get(id=pid)
    except Blood_Donation.DoesNotExist:
        messages.error(request, 'Record not found.')
        return redirect('request_blood')

    record.status = 'Pending' if record.status == 'Approved' else 'Approved'
    record.save()

    url = request.GET.get('data', '/')
    return HttpResponseRedirect(url)
