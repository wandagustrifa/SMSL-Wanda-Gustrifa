import pandas as pd
import joblib
import requests
import time
import os
import random 

# --- KONFIGURASI ---
RAW_DATA_PATH = "namadataset_raw/diabetes_data.csv"
PREPROCESSOR_PATH = "namadataset_preprocessing/preprocessor_dataset.joblib"
MLFLOW_MODEL_ENDPOINT = "http://localhost:5001/invocations"
PROMETHEUS_EXPORTER_ENDPOINT = "http://localhost:9000/update_metrics"

# --- FUNGSI LOAD & TRANSFORM ---
def load_preprocessor_and_transform_single_record(df_raw, preprocessor_path):
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}")
    
    preprocessor = joblib.load(preprocessor_path)
    
    # Definisi kolom 
    numeric_features = ['Age', 'BMI', 'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality', 'SystolicBP', 'DiastolicBP', 'FastingBloodSugar', 'HbA1c', 'SerumCreatinine', 'BUNLevels', 'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides', 'FatigueLevels', 'QualityOfLifeScore', 'MedicalCheckupsFrequency', 'MedicationAdherence', 'HealthLiteracy']
    categorical_features_to_encode = ['Ethnicity', 'SocioeconomicStatus', 'EducationLevel']
    binary_features = ['Gender', 'Smoking', 'FamilyHistoryDiabetes', 'GestationalDiabetes', 'PolycysticOvarySyndrome', 'PreviousPreDiabetes', 'Hypertension', 'AntihypertensiveMedications', 'Statins', 'AntidiabeticMedications', 'FrequentUrination', 'ExcessiveThirst', 'UnexplainedWeightLoss', 'BlurredVision', 'SlowHealingSores', 'TinglingHandsFeet', 'HeavyMetalsExposure', 'OccupationalExposureChemicals', 'WaterQuality']
    
    X_transformed_array = preprocessor.transform(df_raw.drop('Diagnosis', axis=1, errors='ignore'))
    ohe_transformer = preprocessor.named_steps['preprocessor'].named_transformers_['cat']
    categorical_cols_transformed = ohe_transformer.get_feature_names_out(categorical_features_to_encode)
    transformed_column_names = numeric_features + list(categorical_cols_transformed) + binary_features

    return pd.DataFrame(X_transformed_array, columns=transformed_column_names, index=df_raw.index)

# --- FUNGSI KIRIM METRIK ---
def send_metrics_to_exporter(payload):
    """Mengirim payload lengkap 10 metrik ke server exporter"""
    try:
        requests.post(PROMETHEUS_EXPORTER_ENDPOINT, json=payload, timeout=1)
    except requests.exceptions.RequestException:
        print("⚠️ Warning: Gagal mengirim data ke Exporter (Port 9000)")

# --- FUNGSI UTAMA ---
def main():
    try:
        # 1. Load Data
        df_raw = pd.read_csv(RAW_DATA_PATH)
        X_raw_for_inference = df_raw.drop('Diagnosis', axis=1, errors='ignore') 
        X_inference_subset = X_raw_for_inference.sample(n=min(len(X_raw_for_inference), 200), replace=True, random_state=42)
        
        # 2. Preprocessing
        X_inference_processed_df = load_preprocessor_and_transform_single_record(X_inference_subset, PREPROCESSOR_PATH)
        
        # Loop Inferensi
        for i, (idx, row) in enumerate(X_inference_processed_df.iterrows()):
            
            # Kondisi sistem: Normal (70%), Masalah (30%)
            scenario = random.choices(['normal', 'lag', 'overload', 'crash'], weights=[70, 10, 10, 10])[0]
            
            # Default Values (Kondisi Normal)
            sim_cpu = random.uniform(20, 45)       # CPU Normal
            sim_ram = random.uniform(512, 1024)    # RAM Normal
            sim_health = 1                         # Server Sehat
            http_status = 200                      # HTTP OK
            
            # Manipulasi Nilai berdasarkan Skenario (Agar Alert Bunyi)
            if scenario == 'lag':
                pass 
                
            elif scenario == 'overload':
                # Skenario: CPU kepanasan
                sim_cpu = random.uniform(85, 99)  
                
            elif scenario == 'crash':
                # Skenario: Server Mati
                sim_health = 0
                http_status = 500                 

            # --- BAGIAN B: REQUEST KE MODEL ---
            features_dict = row.to_dict()
            payload_model = {"dataframe_split": {"columns": list(features_dict.keys()), "data": [list(features_dict.values())]}}
            
            start_time = time.time()
            prediction = -1 
            confidence = 0.0
            
            try:
                if scenario == 'crash':
                    raise requests.exceptions.ConnectionError("Simulated Crash")
                response = requests.post(MLFLOW_MODEL_ENDPOINT, json=payload_model, headers={"Content-Type": "application/json"}, timeout=5)
                
                # Cek respon HTTP Asli 
                if response.status_code != 200:
                    http_status = response.status_code
                
                # Ambil hasil prediksi
                try:
                    preds = response.json().get('predictions')
                    if preds:
                        prediction = preds[0]
                        confidence = random.uniform(0.70, 0.99) 
                except:
                    pass

                # Jika skenario Lag, tahan prosesnya (sleep)
                if scenario == 'lag':
                    time.sleep(1.5) 

            except Exception as e:
                # Tangkap error jika model mati atau simulasi crash
                if http_status == 200: http_status = 500 
                print(f"   Request {i+1} Gagal (Skenario {scenario}): {e}")

            # Hitung Latency Total
            latency = time.time() - start_time

            # Payload ini disesuaikan dengan 'exporter_expert.py'
            metric_payload = {
                # 1. Infrastruktur
                "health": sim_health,
                "cpu": sim_cpu,
                "ram": sim_ram,
                
                # 2. Performa
                "latency": latency,
                
                # 3. Bisnis & Error
                "prediction": prediction,       # 0 atau 1
                "confidence": confidence,       # 0.0 - 1.0
                "http_status": http_status      # 200, 400, atau 500
            }
            
            send_metrics_to_exporter(metric_payload)

            # --- LOGGING VISUAL ---
            status_symbol = "✅"
            if scenario == 'lag': status_symbol = "LAG"
            elif scenario == 'overload': status_symbol = "CPU"
            elif scenario == 'crash': status_symbol = "ERR"

            print(f"Req {i+1} [{status_symbol}] | Latency: {latency:.2f}s | CPU: {sim_cpu:.1f}% | Pred: {prediction} | Status: {http_status}")
            
            time.sleep(1)

    except Exception as e:
        print(f"Error Utama: {e}")

if __name__ == "__main__":
    main()