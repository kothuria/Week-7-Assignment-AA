from sklearn.ensemble import BaggingClassifier

def get_bagging_model(base_estimator, random_state=42):
    return BaggingClassifier(
        estimator=base_estimator,
        n_estimators=50,
        bootstrap=True,
        oob_score=True,
        random_state=random_state
    )
