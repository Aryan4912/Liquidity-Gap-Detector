"""
Liquidity Gap Detector - FIXED JSON Serialization
"""
import torch
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template
from datetime import datetime
import warnings
import json
warnings.filterwarnings('ignore')

# Import router
from spectral_router import IntelligentRouter, ModelFactory

# Custom JSON encoder to handle numpy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_, np.bool)):
            return bool(obj)
        if isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return super(NumpyEncoder, self).default(obj)

# Initialize Flask with custom encoder
app = Flask(__name__)
app.json_encoder = NumpyEncoder

# Global components
router = IntelligentRouter()
model_factory = ModelFactory()
data_buffer = []
latest_prediction = None
detection_history = []
total_detections = 0
gaps_detected = 0

# Load sample data
print("\n📊 Loading sample data...")
try:
    sample_data = pd.read_csv('sample_data.csv')
    print(f"✅ Loaded {len(sample_data)} samples")
except Exception as e:
    print(f"❌ No sample_data.csv found, creating sample data")
    # Create sample data with liquidity gaps
    timestamps = [f'2024-01-01T00:00:{i:02d}' for i in range(20)]
    data = {
        'timestamp': timestamps,
        'bid_price_1': [100.0 - i*0.01 for i in range(20)],
        'ask_price_1': [100.05 + i*0.01 for i in range(20)],
        'bid_vol_1': [1500 - i*50 for i in range(20)],
        'ask_vol_1': [1200 - i*50 for i in range(20)],
    }
    # Add some liquidity gaps
    data['bid_vol_1'][5] = 100  # Low depth
    data['ask_price_1'][5] = 100.50  # Wide spread
    data['bid_vol_1'][12] = 50  # Very low depth
    data['ask_price_1'][12] = 101.00  # Very wide spread
    
    sample_data = pd.DataFrame(data)

# Model configuration
CONFIG = {
    'sequence_length': 15,
    'event_threshold': 0.9976
}

def compute_features_from_row(row):
    """Extract features from a data row"""
    try:
        # Basic calculations
        best_bid = float(row['bid_price_1'])
        best_ask = float(row['ask_price_1'])
        spread = best_ask - best_bid
        mid_price = (best_ask + best_bid) / 2
        
        # Calculate depth
        bid_depth = float(row['bid_vol_1'])  # Simplified
        
        # Get buffer for historical calculations
        if len(data_buffer) >= 20:
            recent_prices = [d['mid_price'] for d in data_buffer[-20:]]
            recent_spreads = [d['spread'] for d in data_buffer[-20:]]
            recent_depths = [d['bid_depth'] for d in data_buffer[-20:]]
            
            # Rolling statistics
            spread_mean = np.mean(recent_spreads)
            spread_std = np.std(recent_spreads) if len(recent_spreads) > 1 else 0.01
            spread_z = (spread - spread_mean) / (spread_std + 1e-8)
            
            depth_mean = np.mean(recent_depths)
            depth_std = np.std(recent_depths) if len(recent_depths) > 1 else 100
            depth_z = (bid_depth - depth_mean) / (depth_std + 1e-8)
            
            # Volatility
            mid_price_volatility_20 = np.std(recent_prices) if len(recent_prices) > 1 else 0.01
            spread_volatility_20 = np.std(recent_spreads) if len(recent_spreads) > 1 else 0.01
            
            # Momentum
            if len(data_buffer) >= 5:
                mid_price_momentum_5 = (mid_price - data_buffer[-5]['mid_price']) / data_buffer[-5]['mid_price']
            else:
                mid_price_momentum_5 = 0
                
            if len(data_buffer) >= 10:
                depth_momentum_10 = (bid_depth - data_buffer[-10]['bid_depth']) / (data_buffer[-10]['bid_depth'] + 1e-8)
            else:
                depth_momentum_10 = 0
                
        else:
            # Not enough history
            spread_z = 0
            depth_z = 0
            mid_price_volatility_20 = 0.01
            spread_volatility_20 = 0.01
            mid_price_momentum_5 = 0
            depth_momentum_10 = 0
        
        # Returns
        if len(data_buffer) >= 2:
            mid_return = (mid_price - data_buffer[-1]['mid_price']) / data_buffer[-1]['mid_price']
        else:
            mid_return = 0
        
        # Create features dictionary - CONVERT numpy types to Python types
        features = {
            'spread': float(spread),
            'spread_z': float(spread_z),
            'bid_depth_top5': float(bid_depth),
            'depth_z': float(depth_z),
            'mid_return': float(mid_return),
            'mid_price_volatility_20': float(mid_price_volatility_20),
            'spread_volatility_20': float(spread_volatility_20),
            'mid_price_momentum_5': float(mid_price_momentum_5),
            'depth_momentum_10': float(depth_momentum_10),
            'depth_vs_spread_ratio': float(bid_depth / (spread + 1e-8)),
            'mid_price': float(mid_price),
            'timestamp': str(row.get('timestamp', datetime.now().isoformat())),
            'best_bid': float(best_bid),
            'best_ask': float(best_ask)
        }
        
        # Add to buffer
        data_buffer.append({
            'mid_price': float(mid_price),
            'spread': float(spread),
            'bid_depth': float(bid_depth),
            'timestamp': features['timestamp'],
            'best_bid': float(best_bid),
            'best_ask': float(best_ask),
            'features': features
        })
        
        # Keep buffer size manageable
        if len(data_buffer) > 1000:
            data_buffer.pop(0)
        
        return features
        
    except Exception as e:
        print(f"Error computing features: {e}")
        # Return default features
        return {
            'spread': 0.1,
            'spread_z': 0.0,
            'bid_depth_top5': 1000.0,
            'depth_z': 0.0,
            'mid_return': 0.0,
            'mid_price_volatility_20': 0.01,
            'spread_volatility_20': 0.01,
            'mid_price_momentum_5': 0.0,
            'depth_momentum_10': 0.0,
            'depth_vs_spread_ratio': 10000.0,
            'mid_price': 100.0,
            'timestamp': datetime.now().isoformat(),
            'best_bid': 99.95,
            'best_ask': 100.05
        }

def prepare_sequence():
    """Prepare sequence tensor for model input"""
    try:
        sequence = []
        
        # Use the last sequence_length entries from buffer
        if len(data_buffer) >= CONFIG['sequence_length']:
            recent_data = data_buffer[-CONFIG['sequence_length']:]
            
            for data_point in recent_data:
                # Get features from stored data
                features = data_point.get('features', {})
                feature_vector = [
                    features.get('spread', 0.1),
                    features.get('spread_z', 0.0),
                    features.get('bid_depth_top5', 1000.0),
                    features.get('depth_z', 0.0),
                    features.get('mid_return', 0.0),
                    features.get('mid_price_volatility_20', 0.01),
                    features.get('spread_volatility_20', 0.01),
                    features.get('mid_price_momentum_5', 0.0),
                    features.get('depth_momentum_10', 0.0),
                    features.get('depth_vs_spread_ratio', 10000.0)
                ]
                sequence.append(feature_vector)
        else:
            # Not enough history, create default sequence
            feature_vector = [0.1, 0.0, 1000.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.0, 10000.0]
            sequence = [feature_vector] * CONFIG['sequence_length']
        
        return torch.FloatTensor([sequence])
        
    except Exception as e:
        print(f"Error preparing sequence: {e}")
        # Return default sequence
        feature_vector = [0.1, 0.0, 1000.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.0, 10000.0]
        sequence = [feature_vector] * CONFIG['sequence_length']
        return torch.FloatTensor([sequence])

@app.route('/')
def index():
    """Serve the dashboard"""
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_gap():
    """Main detection endpoint - GAP or NO GAP"""
    global total_detections, gaps_detected, latest_prediction, detection_history
    
    try:
        data = request.json if request.json else {}
        sample_index = data.get('sample_index', None)
        
        # Get sample data
        if sample_index is None:
            sample_index = np.random.randint(0, len(sample_data))
        elif sample_index < 0 or sample_index >= len(sample_data):
            sample_index = np.random.randint(0, len(sample_data))
        
        row = sample_data.iloc[sample_index]
        
        print(f"\n🔍 Detection #{total_detections + 1}")
        print(f"   Sample index: {sample_index}")
        print(f"   Bid: {row['bid_price_1']:.2f}, Ask: {row['ask_price_1']:.2f}")
        
        # Compute features
        features = compute_features_from_row(row)
        
        # Get routing decision
        routing = router.analyze_and_route(features)
        selected_model_type = routing['selected_model']
        
        print(f"   Market Regime: {routing['market_regime']}")
        print(f"   Selected Model: {selected_model_type.upper()}")
        
        # Prepare input sequence
        sequence_tensor = prepare_sequence()
        
        # Get model prediction
        result = model_factory.predict(selected_model_type, sequence_tensor)
        
        # Determine final decision - CONVERT numpy bool to Python bool
        ai_gap = bool(result['event_probability'] > CONFIG['event_threshold'])
        rule_gap = bool(features['spread_z'] > 3.5 and features['depth_z'] < -2.5)
        
        if ai_gap and rule_gap:
            final_decision = "GAP"
            confidence = "VERY_HIGH"
            gaps_detected += 1
        elif ai_gap or rule_gap:
            final_decision = "GAP"
            confidence = "HIGH"
            gaps_detected += 1
        else:
            final_decision = "NO GAP"
            confidence = "HIGH"
        
        total_detections += 1
        
        # Create prediction record - CONVERT all numpy types
        latest_prediction = {
            'timestamp': features['timestamp'],
            'decision': final_decision,
            'confidence': confidence,
            'model': selected_model_type,
            'regime': routing['market_regime'],
            'ai_probability': float(result['event_probability']),
            'rule_based': {
                'spread_z': float(features['spread_z']),
                'depth_z': float(features['depth_z']),
                'spread_spike': bool(features['spread_z'] > 3.5),
                'depth_collapse': bool(features['depth_z'] < -2.5)
            },
            'orderbook': {
                'bid': float(features['best_bid']),
                'ask': float(features['best_ask']),
                'spread': float(features['spread']),
                'depth': float(features['bid_depth_top5'])
            },
            'sample_index': int(sample_index)
        }
        
        # Add to history (keep last 50)
        detection_history.append(latest_prediction.copy())
        if len(detection_history) > 50:
            detection_history.pop(0)
        
        print(f"   AI Probability: {result['event_probability']:.4f}")
        print(f"   Final Decision: {final_decision} ({confidence})\n")
        
        # Return response with proper JSON serialization
        response_data = {
            'success': True,
            'timestamp': features['timestamp'],
            'decision': final_decision,
            'confidence': confidence,
            'model_used': selected_model_type,
            'market_regime': routing['market_regime'],
            'ai_probability': float(result['event_probability']),
            'rule_based': {
                'spread_z': float(features['spread_z']),
                'depth_z': float(features['depth_z']),
                'triggered': bool(rule_gap)
            },
            'orderbook': {
                'bid': float(features['best_bid']),
                'ask': float(features['best_ask']),
                'spread': float(features['spread']),
                'depth': float(features['bid_depth_top5'])
            },
            'sample_index': int(sample_index)
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"\n❌ Detection error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e),
            'decision': 'ERROR',
            'confidence': 'LOW'
        }), 500

@app.route('/status')
def status():
    """Get system status"""
    return jsonify({
        'status': 'running',
        'sample_data_size': int(len(sample_data)),
        'buffer_size': int(len(data_buffer)),
        'total_detections': int(total_detections),
        'gaps_detected': int(gaps_detected),
        'models_loaded': list(model_factory.models.keys())
    })

@app.route('/history')
def get_history():
    """Get detection history"""
    # Convert all items in history to JSON-serializable format
    serializable_history = []
    for item in detection_history[-20:]:
        serializable_item = item.copy()
        # Ensure all values are JSON serializable
        for key, value in serializable_item.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, (np.bool_, np.bool)):
                        serializable_item[key][sub_key] = bool(sub_value)
                    elif isinstance(sub_value, np.generic):
                        serializable_item[key][sub_key] = sub_value.item()
            elif isinstance(value, np.generic):
                serializable_item[key] = value.item()
        serializable_history.append(serializable_item)
    
    return jsonify({
        'history': serializable_history,
        'total': int(len(detection_history))
    })

@app.route('/compare')
def compare_models():
    """Compare all 4 models on current data"""
    try:
        # Get latest data point
        if len(sample_data) == 0:
            return jsonify({'error': 'No sample data available'}), 400
            
        sample_index = np.random.randint(0, len(sample_data))
        row = sample_data.iloc[sample_index]
        compute_features_from_row(row)
        
        print(f"\n📊 Comparing all models on sample {sample_index}")
        
        # Get predictions from all models
        comparisons = {}
        sequence_tensor = prepare_sequence()
        
        for model_type in ['rnn', 'lstm', 'hybrid', 'tcn']:
            try:
                result = model_factory.predict(model_type, sequence_tensor)
                gap = bool(result['event_probability'] > CONFIG['event_threshold'])
                comparisons[model_type] = {
                    'gap': gap,
                    'probability': float(result['event_probability']),
                    'decision': 'GAP' if gap else 'NO GAP',
                    'confidence': 'HIGH' if gap else 'LOW'
                }
                print(f"   {model_type.upper()}: {result['event_probability']:.4f} -> {'GAP' if gap else 'NO GAP'}")
            except Exception as e:
                comparisons[model_type] = {
                    'gap': False,
                    'probability': 0.5,
                    'decision': 'ERROR',
                    'confidence': 'ERROR',
                    'error': str(e)
                }
                print(f"   {model_type.upper()}: ERROR - {e}")
        
        return jsonify({
            'success': True,
            'comparisons': comparisons
        })
        
    except Exception as e:
        print(f"Compare error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/clear')
def clear_data():
    """Clear buffer and reset counters"""
    global data_buffer, total_detections, gaps_detected, detection_history
    data_buffer = []
    total_detections = 0
    gaps_detected = 0
    detection_history = []
    print("\n🧹 Data cleared")
    return jsonify({'success': True, 'message': 'Data cleared'})

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 LIQUIDITY GAP DETECTOR")
    print("=" * 60)
    print(f"\n📊 Sample data: {len(sample_data)} records")
    print(f"🤖 Models loaded: {len(model_factory.models)}/{4}")
    
    # Initialize with some data
    print("\n📈 Initializing buffer...")
    for i in range(min(5, len(sample_data))):
        row = sample_data.iloc[i]
        compute_features_from_row(row)
    print(f"✅ Buffer initialized: {len(data_buffer)} entries")
    
    print("\n🌐 Access Dashboard: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)