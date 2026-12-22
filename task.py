import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from warnings import filterwarnings
filterwarnings("ignore")

df=pd.read_csv(r"C:\Users\acer\Downloads\student_data_cleaned.csv")
print(df)
print(df.to_string())

model=LinearRegression()
x=df[["Attendance_Percentage","Previous_Exam_Marks","Assignment_Score","Internal_Marks"]]

print(x)
print(x.to_string())
y=df["Final_Exam_Marks"]
print(y.to_string())
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
res=model.predict([[66.6,55.5,44.4,77.5]])
print(res)

y_pred = model.predict(X_test)
print(y_pred)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)

print("MSE:", mse)

print("R2 Score:", r2)


model=LogisticRegression()


x=df[["Attendance_Percentage","Previous_Exam_Marks","Assignment_Score","Internal_Marks"]]
y=df["Result"]
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

model.fit(X_train, y_train)
print(model.score(X_test, y_test))
data=model.predict([[56.6,52.8,40.3,77.7]])
print(data)

y_pred = model.predict(X_test)
print(y_pred)



plt.plot(df["Attendance_Percentage"])
plt.title("Student Performance Analysis")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()


cm=confusion_matrix(y_test, y_pred)
print(cm)


