from sklearn.neural_network import MLPClassifier


def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=500,
        random_state=42
    )
