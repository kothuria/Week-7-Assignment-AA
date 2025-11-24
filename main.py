from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from data_load import load_data
from preprocess import build_preprocess_pipeline
from base_tree import get_base_model
from bagging import get_bagging_model
from boosting import get_boosting_model
from evaluate import evaluate

def run():
    X, y, data_info = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocess = build_preprocess_pipeline()
    X_train_processed = preprocess.fit_transform(X_train)
    X_test_processed = preprocess.transform(X_test)

    # BASE MODEL
    base = get_base_model()
    base.fit(X_train_processed, y_train)
    base_metrics = evaluate(base, X_test_processed, y_test)

    # BAGGING
    bag_model = get_bagging_model(get_base_model())
    bag_model.fit(X_train_processed, y_train)
    bag_metrics = evaluate(bag_model, X_test_processed, y_test)

    # BOOSTING
    boost_model = get_boosting_model()
    boost_model.fit(X_train_processed, y_train)
    boost_metrics = evaluate(boost_model, X_test_processed, y_test)

    # CV STABILITY
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_cv = cross_val_score(base, X_train_processed, y_train, cv=cv, scoring='f1')
    bag_cv = cross_val_score(bag_model, X_train_processed, y_train, cv=cv, scoring='f1')
    boost_cv = cross_val_score(boost_model, X_train_processed, y_train, cv=cv, scoring='f1')

    print("\n=== FINAL RESULTS ===")
    print("\nBASE METRICS:", base_metrics)
    print("\nBAGGING METRICS:", bag_metrics)
    print("\nBOOSTING METRICS:", boost_metrics)

    print("\nCV Stability (F1 mean ± std):")
    print(f"Base:   {base_cv.mean():.4f} ± {base_cv.std():.4f}")
    print(f"Bagging:{bag_cv.mean():.4f} ± {bag_cv.std():.4f}")
    print(f"Boost:  {boost_cv.mean():.4f} ± {boost_cv.std():.4f}")

if __name__ == "__main__":
    run()
