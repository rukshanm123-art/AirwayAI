from django.db import models
from django.contrib.auth.models import User

DOCTOR_STATUS = ((1, 'Authorised'), (2, 'Unauthorised'))

BLOOD_GROUPS = [
    ('A+', 'A+'), ('A-', 'A-'),
    ('B+', 'B+'), ('B-', 'B-'),
    ('AB+', 'AB+'), ('AB-', 'AB-'),
    ('O+', 'O+'), ('O-', 'O-'),
]


class Patient(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    contact = models.CharField(max_length=20, null=True, blank=True)
    address = models.CharField(max_length=200, null=True, blank=True)
    dob = models.DateField(null=True, blank=True)
    image = models.ImageField(upload_to='patients/', null=True, blank=True)

    class Meta:
        verbose_name = 'Patient'
        verbose_name_plural = 'Patients'
        ordering = ['user__first_name']

    def __str__(self):
        return self.user.get_full_name() or self.user.username


class Doctor(models.Model):
    status = models.IntegerField(choices=DOCTOR_STATUS, null=True, default=2)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    contact = models.CharField(max_length=20, null=True, blank=True)
    address = models.CharField(max_length=200, null=True, blank=True)
    category = models.CharField(max_length=100, null=True, blank=True)
    doj = models.DateField(null=True, blank=True)
    dob = models.DateField(null=True, blank=True)
    image = models.ImageField(upload_to='doctors/', null=True, blank=True)

    class Meta:
        verbose_name = 'Doctor'
        verbose_name_plural = 'Doctors'
        ordering = ['user__first_name']

    def __str__(self):
        return self.user.get_full_name() or self.user.username

    @property
    def is_authorised(self):
        return self.status == 1


class Admin_Helath_CSV(models.Model):
    name = models.CharField(max_length=100, null=True)
    csv_file = models.FileField(upload_to='csv/', null=True, blank=True)

    class Meta:
        verbose_name = 'Health Dataset'
        verbose_name_plural = 'Health Datasets'

    def __str__(self):
        return self.name or 'Unnamed dataset'


class Search_Data(models.Model):
    patient = models.ForeignKey(Patient, on_delete=models.CASCADE, null=True)
    prediction_accuracy = models.FloatField(null=True, blank=True)
    result = models.CharField(max_length=200, null=True, blank=True)
    values_list = models.TextField(null=True, blank=True)
    predict_for = models.CharField(max_length=100, null=True, blank=True)
    uploaded = models.FileField(upload_to='uploads/', null=True, blank=True)
    output = models.FileField(upload_to='trained/', null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True, null=True)

    class Meta:
        verbose_name = 'Prediction Record'
        verbose_name_plural = 'Prediction Records'
        ordering = ['-created']

    def __str__(self):
        return f"{self.patient} — {self.predict_for}"


class Feedback(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    messages = models.TextField(null=True)
    date = models.DateField(auto_now=True)

    class Meta:
        verbose_name = 'Feedback'
        verbose_name_plural = 'Feedback'
        ordering = ['-date']

    def __str__(self):
        # user is a direct User FK — single .username is correct
        return self.user.username if self.user else 'Unknown'


class GeneralHealthProblem(models.Model):
    name = models.CharField(max_length=100, null=True, blank=True)

    def __str__(self):
        return self.name or ''


class Blood_Donation(models.Model):
    STATUS_CHOICES = [('Pending', 'Pending'), ('Approved', 'Approved'), ('Rejected', 'Rejected')]

    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
    user = models.ForeignKey(Patient, on_delete=models.CASCADE, null=True, blank=True)
    blood_group = models.CharField(max_length=5, choices=BLOOD_GROUPS, null=True, blank=True)
    place = models.CharField(max_length=200, null=True, blank=True)
    purpose = models.CharField(max_length=100, null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True, null=True)
    active = models.BooleanField(default=False)

    class Meta:
        verbose_name = 'Blood Donation'
        verbose_name_plural = 'Blood Donations'
        ordering = ['-created']

    def __str__(self):
        # user is a Patient FK → Patient.user is the User
        return self.user.user.username if self.user and self.user.user else 'Unknown'
