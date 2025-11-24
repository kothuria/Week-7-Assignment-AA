from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_preprocess_pipeline():
    pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])
    return pipeline
