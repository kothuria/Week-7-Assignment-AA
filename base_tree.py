from sklearn.tree import DecisionTreeClassifier

def get_base_model(random_state=42):
    return DecisionTreeClassifier(
        max_depth=None,
        min_samples_split=2,
        random_state=random_state
    )
