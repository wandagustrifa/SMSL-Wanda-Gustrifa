from flask import Flask, request, jsonify, Response
from prometheus_client import generate_latest, Gauge, Counter

app = Flask(__name__)

# A. RESOURCE & HEALTH
METRIC_HEALTH = Gauge('app_health_status', 'Status Server (1=Hidup, 0=Mati)')
METRIC_CPU    = Gauge('app_cpu_usage_percent', 'CPU Usage %')
METRIC_RAM    = Gauge('app_memory_usage_mb', 'RAM Usage MB')

# B. PERFORMANCE
METRIC_LATENCY  = Gauge('app_inference_latency_seconds', 'Latency Detik')
METRIC_REQUESTS = Counter('app_requests_total', 'Total Request Masuk')

# C. RELIABILITY (ERROR)
METRIC_ERR_CLIENT = Counter('app_errors_client_total', 'Error 4xx')
METRIC_ERR_SERVER = Counter('app_errors_server_total', 'Error 5xx')

# D. BUSINESS INSIGHT
METRIC_PRED_DIABETES = Counter('app_pred_diabetes_total', 'Total Prediksi Diabetes')
METRIC_PRED_HEALTHY  = Counter('app_pred_healthy_total', 'Total Prediksi Sehat')
METRIC_CONFIDENCE    = Gauge('app_model_confidence', 'Confidence Score')

@app.route('/metrics')
def metrics():
    # Prometheus scrape data 
    return Response(generate_latest(), mimetype='text/plain')

@app.route('/update_metrics', methods=['POST'])
def update_metrics():
    # Terima data dari Inference Code
    data = request.json
    if not data: return jsonify({"error": "No data"}), 400

    # Update Gauge
    if 'health' in data: METRIC_HEALTH.set(data['health'])
    if 'cpu' in data: METRIC_CPU.set(data['cpu'])
    if 'ram' in data: METRIC_RAM.set(data['ram'])
    if 'latency' in data: METRIC_LATENCY.set(data['latency'])
    if 'confidence' in data: METRIC_CONFIDENCE.set(data['confidence'])

    # Update Counter
    METRIC_REQUESTS.inc()
    
    # Logic Error
    http_code = data.get('http_status', 200)
    if 400 <= http_code < 500: METRIC_ERR_CLIENT.inc()
    elif http_code >= 500: METRIC_ERR_SERVER.inc()

    # Logic Bisnis
    pred = data.get('prediction')
    if pred == 1: METRIC_PRED_DIABETES.inc()
    elif pred == 0: METRIC_PRED_HEALTHY.inc()

    return jsonify({"status": "success"}), 200

if __name__ == '__main__':
    print("🚀 EXPORTER BERJALAN DI PORT 9000...")
    app.run(host='0.0.0.0', port=9000)