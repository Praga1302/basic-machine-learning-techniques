import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {'Hours': [2,4,6,8,10,3,5,7],
        'Attendance': [60,70,75,85,95,65,80,90],
        'Marks': [30,45,55,70,90,40,60,78]}
df = pd.DataFrame(data)

X = df[['Hours', 'Attendance']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)
print("Prediction:", model.predict(X_test))
print("Coefficients:", model.coef_)
