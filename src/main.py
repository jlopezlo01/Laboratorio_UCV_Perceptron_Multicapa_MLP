import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.model import build_model
from src.evaluate import evaluate


df = pd.read_csv('data/customer_churn.csv')

df = df.dropna()

encoder = LabelEncoder()

for column in df.select_dtypes(include='object').columns:
    df[column] = encoder.fit_transform(df[column])

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

model = build_model()

model.fit(X_train, y_train)

accuracy = evaluate(model, X_test, y_test)

print(f'Accuracy: {accuracy:.4f}')
