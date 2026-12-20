"""Download parkinsons.data from UCI into data/, then run: python train_voice.py"""
import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score
from features import FEATURES

df = pd.read_csv("data/parkinsons.data")
X, y = df[FEATURES], df["status"]
groups = df["name"].str.extract(r"(S\d+)")[0]          # subject id: keeps one person's clips together

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
svm = make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced"))
cv = GroupKFold(n_splits=5)
for name, m in [("RandomForest", rf), ("SVM", svm)]:
    print(name, "subject-wise CV acc:", cross_val_score(m, X, y, cv=cv, groups=groups).mean().round(4))

tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups))
rf.fit(X.iloc[tr], y.iloc[tr]); p = rf.predict(X.iloc[te])
print("Test accuracy:", accuracy_score(y.iloc[te], p).round(4), "F1:", f1_score(y.iloc[te], p).round(4))
rf.fit(X, y); joblib.dump(rf, "models/voice_rf.joblib")
