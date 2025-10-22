import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
try:
    data=pd.read_csv("Students Performance Dataset.csv")
except FileNotFoundError:
    print("Dataset File Not found")
    exit()

feature=[
    'Projects_Score',
    'Final_Score',
    'Midterm_Score',
    'Assignments_Avg'
]
target='Total_Score'
x=data[feature]
y=data[target]
x=x.fillna(x.mean())
y=y.fillna(y.mean())
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)

predictions=model.predict(x_test)
r2=r2_score(y_test,predictions)
mae=mean_absolute_error(y_test,predictions)
print(f"r^2 Score(Accuracy):{r2:.4f}")
print(f"Mean Absolute error:{mae:.4f}")
def prediction():
    prjct_score=float(input("enter your project score:"))
    final_score=float(input("enter your final score:"))
    midterm=float(input("enter your midterm score:"))
    assig_avg=float(input("enter your assigment average score:"))

    st_data=[[prjct_score,final_score,midterm,assig_avg]]
    prediction_new=model.predict(st_data)
    print(f"Total Score is :{prediction_new[0]:.2f}")
prediction()




