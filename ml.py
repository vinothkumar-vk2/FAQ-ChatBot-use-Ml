from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
import os

path="data.json"
def load(path):
    with open(path,"r") as f:
        return json.load(f)

def build_model(data):
    question=[t["question"] for t in data]
    vec=TfidfVectorizer()
    x=vec.fit_transform(question)
    return vec,x

def prdict(user,vec,x):
    user_vec=vec.transform([user])
    score=cosine_similarity(user_vec,x)
    return score


def get_ans(tex,score):
    best=score.argmax()
    return tex[best]["answer"]
   
data=load(path)
vec,x=build_model(data)
user=input("Ask me : ")
score=prdict(user,vec,x)
answer=get_ans(data,score)
print(answer)

