import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
import ssl
from folktables import ACSDataSource, ACSEmployment

# Fix SSL certificate verification issue for requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Create a session with SSL verification disabled
session = requests.Session()
session.verify = False

# Monkey patch the requests.get function to use our session
original_get = requests.get
requests.get = lambda *args, **kwargs: session.get(*args, **kwargs)

data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
acs_data = data_source.get_data(states=["AL"], download=True)
features, label, group = ACSEmployment.df_to_numpy(acs_data)

# Calculate employment statistics
import numpy as np
employment_rate = np.mean(label)
total_people = len(label)
employed_people = np.sum(label)
unemployed_people = total_people - employed_people

print(f"Total people in dataset: {total_people}")
print(f"Employed people: {employed_people}")
print(f"Unemployed people: {unemployed_people}")
print(f"Employment rate: {employment_rate:.3f} ({employment_rate*100:.1f}%)")

# Let's look at age distribution to understand the low employment rate
age_feature_idx = ACSEmployment.features.index('AGEP')
ages = features[:, age_feature_idx]

print(f"\nAge Distribution Analysis:")
print(f"Under 16: {np.sum(ages < 16)} people ({np.mean(ages < 16)*100:.1f}%)")
print(f"Working age (16-64): {np.sum((ages >= 16) & (ages <= 64))} people ({np.mean((ages >= 16) & (ages <= 64))*100:.1f}%)")
print(f"Retirement age (65+): {np.sum(ages >= 65)} people ({np.mean(ages >= 65)*100:.1f}%)")

# Employment rate for working-age population only
working_age_mask = (ages >= 16) & (ages <= 64)
working_age_employment_rate = np.mean(label[working_age_mask])
print(f"\nEmployment rate for working-age population (16-64): {working_age_employment_rate:.3f} ({working_age_employment_rate*100:.1f}%)")
