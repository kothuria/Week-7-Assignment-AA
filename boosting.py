from sklearn.ensemble import GradientBoostingClassifier

def get_boosting_model(random_state=42):
    return GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=random_state
    )
