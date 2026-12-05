"""Optional supervised NLP experiment on 20 Newsgroups official train/test splits."""
import json
from pathlib import Path
from sklearn.datasets import fetch_20newsgroups
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score,StratifiedKFold
import joblib

def main():
    train=fetch_20newsgroups(subset='train',remove=('headers','footers','quotes'));test=fetch_20newsgroups(subset='test',remove=('headers','footers','quotes'))
    report={};best=None;score=-1
    for model in [MultinomialNB(),LogisticRegression(max_iter=1000),LinearSVC()]:
        pipe=make_pipeline(TfidfVectorizer(max_features=50000,ngram_range=(1,2),min_df=2),model)
        name=type(model).__name__;cv=cross_val_score(pipe,train.data,train.target,cv=StratifiedKFold(3,shuffle=True,random_state=42),scoring='f1_macro').mean()
        pipe.fit(train.data,train.target);report[name]={'cv_macro_f1':float(cv),'test':classification_report(test.target,pipe.predict(test.data),output_dict=True,zero_division=0)}
        if cv>score:best=pipe;score=cv
    Path('artifacts').mkdir(exist_ok=True);joblib.dump({'model':best,'labels':train.target_names},'artifacts/classifier.joblib');Path('artifacts/classification.json').write_text(json.dumps(report,indent=2));print('Saved evaluation and selected model.')
if __name__=='__main__':main()
