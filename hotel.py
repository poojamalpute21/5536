# =========================================
# IMPORT REQUIRED LIBRARIES
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import string

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA


# =========================================
# LOAD DATASET
# =========================================
df = pd.read_csv("hotel_bookings.csv")

print("\nHEAD")
print(df.head())

print("\nINFO")
print(df.info())

print("\nDESCRIBE")
print(df.describe())

print("\nSAMPLE")
print(df.sample(5))


# =========================================
# HANDLING MISSING VALUES (MEAN, MEDIAN, MODE)
# =========================================

# Numerical columns → Mean
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Categorical columns → Mode
cat_cols = df.select_dtypes(include=['object', 'string']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])



# =========================================
# HANDLING DUPLICATE RECORDS
# =========================================
df.drop_duplicates(inplace=True)


# =========================================
# OUTLIER DETECTION & REMOVAL (IQR METHOD)
# Using 'adr' column
# =========================================
Q1 = df['adr'].quantile(0.25)
Q3 = df['adr'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['adr'] >= Q1 - 1.5 * IQR) &
        (df['adr'] <= Q3 + 1.5 * IQR)]


# =========================================
# HANDLING INCONSISTENT DATA
# =========================================
for col in cat_cols:
    df[col] = df[col].str.lower().str.strip()


# =========================================
# DATA TYPE CONVERSION (DATE) – FIXED
# =========================================
df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['arrival_date_month'] + '-' +
    df['arrival_date_day_of_month'].astype(str),
    format='%Y-%B-%d',
    errors='coerce'
)



# =========================================
# SCALING DATA (STANDARDIZATION)
# =========================================
scaler = StandardScaler()
df[['adr']] = scaler.fit_transform(df[['adr']])


# =========================================
# NORMALIZATION (MIN-MAX)
# =========================================
minmax = MinMaxScaler()
df[['adr']] = minmax.fit_transform(df[['adr']])


# =========================================
# BINNING
# =========================================
df['adr_category'] = pd.cut(
    df['adr'],
    bins=3,
    labels=['Low', 'Medium', 'High']
)


# =========================================
# EXPLORATORY DATA ANALYSIS (EDA)
# =========================================

# Mean, Median, Mode
print("\nMEAN:", df['adr'].mean())
print("MEDIAN:", df['adr'].median())
print("MODE:", df['adr'].mode())

# Histogram
plt.hist(df['adr'])
plt.title("ADR Histogram")
plt.show()

# Bar Chart
df['hotel'].value_counts().plot(kind='bar')
plt.title("Hotel Type Count")
plt.show()

# Scatter Plot
plt.scatter(df['adults'], df['adr'])
plt.xlabel("Adults")
plt.ylabel("ADR")
plt.title("Adults vs ADR")
plt.show()


# =========================================
# FEATURE ENGINEERING
# =========================================

# One Hot Encoding
df = pd.get_dummies(df, columns=['hotel'], drop_first=True)

# Dummy Variable Creation
meal_dummy = pd.get_dummies(df['meal'])
df = pd.concat([df, meal_dummy], axis=1)

# Label Encoding
le = LabelEncoder()
df['country_encoded'] = le.fit_transform(df['country'])

# Feature Extraction
df['total_guests'] = df['adults'] + df['children'] + df['babies']

# Feature Scaling
df[['total_guests']] = StandardScaler().fit_transform(df[['total_guests']])


# =========================================
# DIMENSIONALITY REDUCTION (PCA)
# =========================================
pca = PCA(n_components=2)
pca_data = pca.fit_transform(df.select_dtypes(include=np.number))

print("\nPCA OUTPUT (First 5 Rows)")
print(pca_data[:5])


# =========================================
# TEXT DATA PROCESSING
# =========================================

# Lower Casing
df['country'] = df['country'].str.lower()

# Removing Punctuation
df['country'] = df['country'].str.replace('[^\w\s]', '', regex=True)

# Tokenization
df['country_tokens'] = df['country'].apply(lambda x: x.split())

print("\nTEXT PROCESSING DONE SUCCESSFULLY")
