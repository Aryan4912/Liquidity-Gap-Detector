import requests
import json

print("🧪 Testing Liquidity Gap Detector API")
print("=" * 50)

# Test 1: Status
print("\n1. Testing /status endpoint:")
response = requests.get("http://localhost:5000/status")
print(f"   Status: {response.status_code}")
print(f"   Response: {json.dumps(response.json(), indent=2)}")

# Test 2: Single detection
print("\n2. Testing /detect endpoint:")
response = requests.post("http://localhost:5000/detect", 
                         json={},
                         headers={"Content-Type": "application/json"})
data = response.json()
print(f"   Status: {response.status_code}")
print(f"   Decision: {data.get('decision')}")
print(f"   Model Used: {data.get('model_used')}")
print(f"   AI Probability: {data.get('ai_probability', 0):.4f}")

# Test 3: Compare all models
print("\n3. Testing /compare endpoint:")
response = requests.get("http://localhost:5000/compare")
data = response.json()
if data.get('success'):
    comparisons = data.get('comparisons', {})
    for model, result in comparisons.items():
        prob = result.get('probability', 0)
        decision = result.get('decision', 'ERROR')
        print(f"   {model.upper()}: {prob:.4f} -> {decision}")

print("\n✅ Testing complete!")
print("🌐 Open http://localhost:5000 in your browser for the dashboard")