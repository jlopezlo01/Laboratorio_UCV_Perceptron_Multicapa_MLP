"""Compara las tres arquitecturas solicitadas en el Reto MIT."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder


ARCHITECTURES = [(8,), (16, 8), (32, 16, 8)]


def prepare_data(path):
    df = pd.read_csv(path).dropna().copy()
    encoder = LabelEncoder()
    for column in df.select_dtypes(include="object").columns:
        df[column] = encoder.fit_transform(df[column])
    x = df.drop("Churn", axis=1)
    y = df["Churn"]
    return train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )


def compare_models(x_train, x_test, y_train, y_test):
    rows = []
    for layers in ARCHITECTURES:
        model = MLPClassifier(
            hidden_layer_sizes=layers,
            activation="relu",
            max_iter=500,
            random_state=42,
        )
        start = perf_counter()
        model.fit(x_train, y_train)
        training_seconds = perf_counter() - start
        accuracy = accuracy_score(y_test, model.predict(x_test))
        parameter_count = sum(weights.size for weights in model.coefs_) + sum(
            biases.size for biases in model.intercepts_
        )
        rows.append(
            {
                "hidden_layer_sizes": str(layers),
                "hidden_layers": len(layers),
                "hidden_neurons": sum(layers),
                "trainable_parameters": int(parameter_count),
                "accuracy": float(accuracy),
                "training_seconds": float(training_seconds),
                "iterations": int(model.n_iter_),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/customer_churn.csv")
    parser.add_argument("--results", default="results/mit_challenge.csv")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(args.data)
    results = compare_models(x_train, x_test, y_train, y_test)
    print(results.to_string(index=False, formatters={"training_seconds": "{:.3f}".format}))
    output = Path(args.results)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(f"\nResultados guardados en {output}")


if __name__ == "__main__":
    main()
