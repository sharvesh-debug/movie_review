import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

tfidf=TfidfVectorizer(stop_words='english')
df=pd.read_csv('IMDB Dataset.csv')

train,test=train_test_split(df,random_state=0,test_size=0.33)
train_x,train_y=train['review'],train['sentiment']
test_x,test_y=test['review'],test['sentiment']
test_vector=tfidf.fit_transform(test_x)
train_vector=tfidf.transform(train_x)

# classify using svm

scv=SVC(kernel='linear')
svc.fit(train_vector,train_y)
print(svc.predict(tfidf.transform(["movie was not so nice"])))


# using decision tree

dc_tree=DecisionTreeClassifier()
dc_tree.fit(train_vector,train_y)

#using naive bayes

gnb=GaussianNB()
gnb.fit(train_vector.toarray(),train_y)

#using logistic regression

log_reg=LogisticRegression()
log_reg.fit(train_vector,train_y)

#confusion matrix 
print("svc: ")
print(confusion_matrix(text_y,svc.predict(vector_test_x)))
print("Decision Tree: ")
print(confusion_matrix(text_y,dc_tree.predict(vector_test_x)))
print(" naive bayes: ")
print(confusion_matrix(text_y,gnb.predict(vector_test_x.toarray())))
print("logistic regression")
print(confusion_matrix(text_y,log_reg.predict(vector_test_x)))






