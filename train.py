from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


def main() -> None:
    iris = load_iris()
    X, y = iris.data, iris.target

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    model_path = Path(__file__).parent / "model.joblib"
    joblib.dump(model, model_path)
    print(f"Model trained and saved to {model_path}")


if __name__ == "__main__":
    main()
