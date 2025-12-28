import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri('http://127.0.0.1:5000/')

def train_model(input_filepath):
    print(f"Memuat data yang sudah diproses dari: {input_filepath}")
    df_preprocessed = pd.read_csv(input_filepath)

    # Pisahkan fitur (X) dan target (y)
    X = df_preprocessed.drop('Diagnosis', axis=1)
    y = df_preprocessed['Diagnosis']

    # Pembagian Data Pelatihan dan Pengujian
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="LogisticRegression_Baseline"):
        mlflow.sklearn.autolog()

        # Model
        model = LogisticRegression(solver='liblinear', random_state=42)
        model.fit(X_train, y_train)

        # Prediksi
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Log parameter
        mlflow.log_param("solver", 'liblinear')
        mlflow.log_param("random_state", 42)

        # Log metrik secara manual
        mlflow.log_metric("accuracy", accuracy)
        
        print(f"Run ID: {mlflow.active_run().info.run_id}")
        print(f"MLflow UI URL: {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    preprocessed_data_path = 'namadataset_preprocessing/preprocessed_diabetes_data.csv' 
    train_model(preprocessed_data_path)