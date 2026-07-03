import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# 1. Load the data
df = pd.read_csv('data.csv', header=None, names=['Exam1', 'Exam2', 'Admitted'])

# 2. Train the model
X = df[['Exam1', 'Exam2']]
y = df['Admitted']
model = LogisticRegression()
model.fit(X, y)

# 3. Calculate the Decision Boundary
# The boundary is defined by: intercept + coef1 * x1 + coef2 * x2 = 0
# Solving for x2: x2 = -(intercept + coef1 * x1) / coef2
intercept = model.intercept_[0]
coef1, coef2 = model.coef_[0]

# Define the range of x1 to draw the line
x1_vals = np.array([df['Exam1'].min(), df['Exam1'].max()])
x2_vals = -(intercept + coef1 * x1_vals) / coef2

# 4. Plotting
plt.figure(figsize=(10, 6))

# Plot data points
admitted = df[df['Admitted'] == 1]
not_admitted = df[df['Admitted'] == 0]

plt.scatter(admitted['Exam1'], admitted['Exam2'], marker='+', c='green', label='Admitted')
plt.scatter(not_admitted['Exam1'], not_admitted['Exam2'], marker='o', c='red', label='Not Admitted')

# Plot the decision boundary
plt.plot(x1_vals, x2_vals, label='Decision Boundary', c='blue', linewidth=2)

# Labeling
plt.xlabel('Exam 1 Score')
plt.ylabel('Exam 2 Score')
plt.legend()
plt.title('Student Admission: Logistic Regression Decision Boundary')
plt.grid(True)
plt.show()
