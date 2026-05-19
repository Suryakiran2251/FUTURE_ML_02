#!/usr/bin/env python
# coding: utf-8

# ###  Support Ticket Classification using Machine Learning

# **PROJECT DESCRIPTION**

# **This project is developed to classify customer support**
# 
# - tickets into different categories using Machine Learning.
# - Customer support systems receive thousands of tickets daily.
# - Manually identifying ticket types takes time and effort.
# - This system automatically analyzes customer complaint text and predicts the category of the issue.
# 

# In[2]:


# Import warnings library
import warnings

# Ignore unnecessary warning messages
warnings.filterwarnings('ignore')


# In[3]:


# Import pandas and numpy for data handling
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Import visualization libraries
import seaborn as sns
import matplotlib.pyplot as plt


# In[4]:


# Create sample support ticket dataset

data = {

    # Customer complaint messages
    'Ticket': [
        'Payment failed but money deducted',
        'App crashes after update',
        'Unable to login to account',
        'Delivery is delayed',
        'Refund not received',
        'Website loading very slowly',
        'Order cancelled automatically',
        'Account hacked issue',
        'Payment issue in order',
        'App not opening properly'
    ],

    # Corresponding ticket categories
    'Category': [
        'Billing',
        'Technical',
        'Account',
        'Delivery',
        'Billing',
        'Technical',
        'Delivery',
        'Account',
        'Billing',
        'Technical'
    ]
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Display first few rows
print(df.head())


# In[7]:


# Define feature variable and target variable

# Input text data
X = df['Ticket']

# Output category data
y = df['Category']


# In[8]:


# Display complete dataset
print(df)


# In[9]:


# Display first few feature values
print(X.head())


# In[10]:


# Display first few target values
print(y.head())


# In[11]:


# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# In[12]:


# Convert text data into numerical format using TF-IDF

vectorizer = TfidfVectorizer()

# Fit and transform training data
X_train = vectorizer.fit_transform(X_train)

# Transform testing data
X_test = vectorizer.transform(X_test)

print("Text vectorization completed")


# In[13]:


# Create Naive Bayes classification model

model = MultinomialNB()

# Train the model using training data
model.fit(X_train, y_train)

print("Model trained successfully")


# In[14]:


# Predict ticket categories for test data

y_pred = model.predict(X_test)

# Calculate accuracy score
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy Score:", accuracy)


# In[15]:


# Create new customer support ticket

new_ticket = ["My payment failed during transaction"]

# Convert text into vector format
new_ticket_vector = vectorizer.transform(new_ticket)

# Predict category
prediction = model.predict(new_ticket_vector)

print("Predicted Category:", prediction[0])


# In[16]:


# Visualize support ticket categories

sns.countplot(x='Category', data=df)

# Add graph title
plt.title("Support Ticket Categories")

# Display graph
plt.show()


# In[ ]:




