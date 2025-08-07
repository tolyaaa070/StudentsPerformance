from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

student_app = FastAPI()


class Student(BaseModel):
    gender : str
    race_ethnicity : str
    parental_level : str
    lunch :str
    test : str
    math_score : float
    reading_score :float

@student_app.post('/predict')
async def check_score(student :Student):
    d_student = student.dict()

    new_gender = d_student.pop('gender')
    gender0_1 = [1 if new_gender == 'male' else 0]
    new_race_ethnicity = d_student.pop('race_ethnicity')
    race_ethnicity0_1 = [
        1 if new_race_ethnicity == 'group B' else 0,
        1 if new_race_ethnicity == 'group C' else 0,
        1 if new_race_ethnicity == 'group E' else 0,
        1 if new_race_ethnicity == 'group D' else 0,
    ]

    new_parent = d_student.pop('parental_level')
    parent0_1 = [
        1 if new_parent == "bachelor's degree" else 0,
        1 if new_parent == "high school" else 0,
        1 if new_parent == "master's degree" else 0,
        1 if new_parent == "some college" else 0,
        1 if new_parent == "some high school" else 0
    ]
    new_lunch = d_student.pop('lunch')
    lunch0_1 = [
        1 if new_lunch == 'standard' else 0
    ]

    new_test = d_student.pop('test')
    test0_1 = [
        1 if new_test == 'none' else 0
    ]
    fetures = list(d_student.values()) + gender0_1 + race_ethnicity0_1 + parent0_1 + test0_1 + lunch0_1
    scaled = scaler.transform([fetures])
    pred = model.predict(scaled)[0]
    return {'Примерный балл по writing score' : round(pred , 2)}






























if __name__ == '__main__':
    uvicorn.run(student_app , host = '127.0.0.1' , port =8000)

