import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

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
print(confusion_matrix(test_y,svc.predict(test_vector),labels=['positive','negative']))
print("Decision Tree: ")
print(confusion_matrix(test_y,dc_tree.predict(test_vector),labels=['positive','negative']))
print(" naive bayes: ")
print(confusion_matrix(test_y,gnb.predict(test_vector.toarray()),labels=['positive','negative']))
print("logistic regression")
print(confusion_matrix(test_y,log_reg.predict(test_vector),labels=['positive','negative']))

#accuracy

print("svc: ")
print(svc.score(test_vector,test_y))
print("Decision Tree: ")
print(dc_tree.score(test_vector,test_y))
print(" naive bayes: ")
print(gnb.score(test_vector.toarray(),test_y))
print("logistic regression")
print(log_reg.score(test_vector,test_y))

#F1 Score

print("svc: ")
print(f1_score(test_y,svc.predict(test_vector),labels=['positive','negative'],average=None))
print("Decision Tree: ")
print(f1_score(test_y,dc_tree.predict(test_vector),labels=['positive','negative'],average=None))
print(" naive bayes: ")
print(f1_score(test_y,gnb.predict(test_vector.toarray()),labels=['positive','negative'],average=None))
print("logistic regression")
print(f1_score(test_y,log_reg.predict(test_vector),labels=['positive','negative'],average=None))

# Classification report

print("svc: ")
print(classification_report(test_y,svc.predict(test_vector),labels=['positive','negative']))
print("Decision Tree: ")
print(classification_report(test_y,dc_tree.predict(test_vector),labels=['positive','negative']))
print(" naive bayes: ")
print(classification_report(test_y,gnb.predict(test_vector.toarray()),labels=['positive','negative']))
print("logistic regression")
print(classification_report(test_y,log_reg.predict(test_vector),labels=['positive','negative']))







