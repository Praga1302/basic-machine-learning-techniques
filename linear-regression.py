import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {'Hours': [1,2,3,4,5,6,7,8,9,10],
        'Marks': [20,35,40,50,55,65,70,80,85,95]}
df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)

print("Prediction:", model.predict(X_test))
print("Accuracy:", r2_score(y_test, model.predict(X_test)))
