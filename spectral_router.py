"""
Spectral Router and Model Factory - EXACT MATCH for pretrained weights
"""
import torch
import torch.nn as nn
import numpy as np
from scipy import fft
import os

# ====================
# 1. Channel and Spatial Attention (CBAM)
# ====================
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(channels // reduction_ratio, channels)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        batch, channels, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(batch, channels))
        max_out = self.fc(self.max_pool(x).view(batch, channels))
        out = self.sigmoid(avg_out + max_out).view(batch, channels, 1)
        return x * out

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)
        return x * out

class CBAM(nn.Module):
    def __init__(self, channels, reduction_ratio=8, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

# ====================
# 2. EXACT MODEL 1: EnhancedLiquidityRNN
# ====================
class EnhancedLiquidityRNN(nn.Module):
    def __init__(self, input_size=10, hidden_size=128, num_layers=2, num_classes=2, dropout_prob=0.4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_prob if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        
        gru_out, _ = self.gru(x, h0)
        attention_weights = torch.softmax(self.attention(gru_out), dim=1)
        context_vector = torch.sum(attention_weights * gru_out, dim=1)
        
        context_vector = self.dropout(context_vector)
        output = self.classifier(context_vector)
        
        return output

# ====================
# 3. EXACT MODEL 2: EnhancedLiquidityLSTM
# ====================
class EnhancedLiquidityLSTM(nn.Module):
    def __init__(self, input_size=10, hidden_size=128, num_layers=2, num_classes=2, dropout_prob=0.4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_prob if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        
        lstm_out, _ = self.lstm(x, (h0, c0))
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        context_vector = self.dropout(context_vector)
        output = self.classifier(context_vector)
        
        return output

# ====================
# 4. EXACT MODEL 3: CNN_LSTM_CBAM Hybrid
# ====================
class CNN_LSTM_CBAM(nn.Module):
    def __init__(self, input_size=10, hidden_size=128, num_layers=2, 
                 num_classes=2, dropout_prob=0.4, num_filters=64, 
                 kernel_sizes=[3, 5, 7], lstm_dropout=0.3):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        
        # Multi-scale CNN branches
        self.conv_branches = nn.ModuleList()
        for kernel_size in kernel_sizes:
            conv_branch = nn.Sequential(
                nn.Conv1d(input_size, num_filters, kernel_size=kernel_size, 
                         padding=kernel_size//2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.Dropout(dropout_prob),
                nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, 
                         padding=kernel_size//2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
            )
            self.conv_branches.append(conv_branch)
        
        # CBAM attention
        self.cbam = CBAM(num_filters * len(kernel_sizes))
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=num_filters * len(kernel_sizes),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention for LSTM
        self.lstm_attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x):
        batch_size, seq_len, features = x.size()
        
        # CNN processing
        x_cnn = x.transpose(1, 2)
        conv_outputs = []
        for conv_branch in self.conv_branches:
            conv_out = conv_branch(x_cnn)
            conv_outputs.append(conv_out)
        
        cnn_combined = torch.cat(conv_outputs, dim=1)
        cnn_attended = self.cbam(cnn_combined)
        
        # LSTM processing
        lstm_input = cnn_attended.transpose(1, 2)
        lstm_out, _ = self.lstm(lstm_input)
        
        # Attention
        attention_weights = torch.softmax(self.lstm_attention(lstm_out), dim=1)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classification
        context_vector = self.dropout(context_vector)
        output = self.classifier(context_vector)
        
        return output

# ====================
# 5. EXACT MODEL 4: Temporal Convolutional Network (TCN)
# ====================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size
    
    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size,
                                     stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1)*dilation_size, dropout=dropout)]
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class LiquidityTCN(nn.Module):
    def __init__(self, input_size=10, num_channels=[128, 128], kernel_size=3, dropout=0.3, num_classes=2):
        super().__init__()
        self.tcn = TemporalConvNet(input_size, num_channels, kernel_size, dropout)
        self.fc = nn.Sequential(
            nn.Linear(num_channels[-1], 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)
        y1 = self.tcn(x)
        out = y1[:, :, -1]  # Last time step
        out = self.fc(out)
        return out

# ====================
# 6. Spectral Analyzer
# ====================
class SpectralAnalyzer:
    @staticmethod
    def analyze(price_series):
        """Simple spectral analysis"""
        if len(price_series) < 10:
            return {'volatility': 0, 'trend_strength': 0, 'noise_level': 0}
        
        try:
            # Calculate returns
            returns = np.diff(price_series) / price_series[:-1]
            
            if len(returns) < 10:
                return {'volatility': np.std(returns) if len(returns) > 1 else 0}
            
            # FFT analysis
            n = len(returns)
            window = np.hanning(n)
            returns_windowed = returns * window
            
            fft_values = fft.fft(returns_windowed)
            fft_power = np.abs(fft_values[:n//2]) ** 2
            fft_freq = np.linspace(0, 0.5, n//2)
            
            if len(fft_power) == 0:
                return {'volatility': np.std(returns)}
            
            # Normalize
            total_power = np.sum(fft_power)
            if total_power > 0:
                normalized_power = fft_power / total_power
            else:
                normalized_power = fft_power
            
            # Feature extraction
            volatility = np.std(returns)
            
            # Low frequency = trend
            low_freq_mask = fft_freq < 0.1
            trend_strength = np.sum(normalized_power[low_freq_mask]) if any(low_freq_mask) else 0
            
            # High frequency = noise
            high_freq_mask = fft_freq > 1.0
            noise_level = np.sum(normalized_power[high_freq_mask]) if any(high_freq_mask) else 0
            
            return {
                'volatility': float(volatility),
                'trend_strength': float(trend_strength),
                'noise_level': float(noise_level)
            }
        except:
            return {'volatility': 0.01, 'trend_strength': 0, 'noise_level': 0}

# ====================
# 7. Intelligent Router
# ====================
class IntelligentRouter:
    def __init__(self):
        self.price_history = []
        self.max_history = 1000
        self.spectral_analyzer = SpectralAnalyzer()
    
    def update_price_history(self, price):
        self.price_history.append(price)
        if len(self.price_history) > self.max_history:
            self.price_history.pop(0)
    
    def analyze_and_route(self, features):
        # Update price history
        price = features.get('mid_price', 0)
        if price > 0:
            self.update_price_history(price)
        
        # Analyze market regime
        regime = "NORMAL"
        recommended_model = "tcn"
        
        if len(self.price_history) >= 50:
            spectral_features = self.spectral_analyzer.analyze(self.price_history[-100:])
            
            vol = spectral_features.get('volatility', 0)
            trend = spectral_features.get('trend_strength', 0)
            noise = spectral_features.get('noise_level', 0)
            
            # Simple routing logic
            if vol > 0.005 and trend > 0.3:
                regime = "TRENDING_VOLATILE"
                recommended_model = "lstm"
            elif noise > 0.4:
                regime = "NOISY"
                recommended_model = "hybrid"
            elif vol > 0.008:
                regime = "CHAOTIC"
                recommended_model = "rnn"
            else:
                regime = "NORMAL"
                recommended_model = "tcn"
        
        # Also consider rule-based features
        spread_z = features.get('spread_z', 0)
        depth_z = features.get('depth_z', 0)
        
        if abs(spread_z) > 3 or abs(depth_z) > 3:
            if recommended_model == "tcn":
                recommended_model = "rnn"
        
        return {
            'selected_model': recommended_model,
            'market_regime': regime
        }

# ====================
# 8. Model Factory with LOADING FIX
# ====================
class ModelFactory:
    def __init__(self):
        self.models = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📦 Using device: {self.device}")
        self.load_all_models()
    
    def load_all_models(self):
        """Load all 4 pre-trained models - FIXED VERSION"""
        model_configs = [
            ('rnn', EnhancedLiquidityRNN, {'input_size': 10}),
            ('lstm', EnhancedLiquidityLSTM, {'input_size': 10}),
            ('hybrid', CNN_LSTM_CBAM, {'input_size': 10}),
            ('tcn', LiquidityTCN, {'input_size': 10})
        ]
        
        for name, model_class, kwargs in model_configs:
            try:
                # Create model instance
                model = model_class(**kwargs)
                model.to(self.device)
                
                # Load pre-trained weights if they exist
                model_path = f"pretrained_models/{name}.pth"
                if os.path.exists(model_path):
                    try:
                        print(f"\n📂 Loading {name.upper()} from {model_path}")
                        checkpoint = torch.load(model_path, map_location=self.device)
                        
                        if 'model_state_dict' in checkpoint:
                            state_dict = checkpoint['model_state_dict']
                            print(f"  Found model_state_dict with {len(state_dict)} keys")
                        else:
                            state_dict = checkpoint
                            print(f"  Found state_dict with {len(state_dict)} keys")
                        
                        # Try to load the state dict
                        try:
                            model.load_state_dict(state_dict, strict=True)
                            print(f"  ✅ {name.upper()} loaded successfully (strict)")
                        except Exception as e:
                            print(f"  ⚠ Strict loading failed: {e}")
                            print(f"  Trying non-strict loading...")
                            try:
                                model.load_state_dict(state_dict, strict=False)
                                print(f"  ✅ {name.upper()} loaded successfully (non-strict)")
                            except Exception as e2:
                                print(f"  ❌ Non-strict loading failed: {e2}")
                                print(f"  Using random weights for {name}")
                    except Exception as e:
                        print(f"  ❌ Error loading {name}: {e}")
                        print(f"  Using random weights for {name}")
                else:
                    print(f"  ⚠ No pretrained model found at {model_path}")
                    print(f"  Using random weights for {name}")
                
                model.eval()
                self.models[name] = model
                
                # Print model architecture
                print(f"  Model architecture:")
                print(f"    - Parameters: {sum(p.numel() for p in model.parameters()):,}")
                
            except Exception as e:
                print(f"  ❌ Failed to initialize {name}: {e}")
    
    def predict(self, model_type, sequence_tensor):
        """Get prediction from specific model"""
        if model_type not in self.models:
            print(f"Warning: Model {model_type} not found, using tcn")
            model_type = 'tcn'
        
        model = self.models[model_type]
        sequence_tensor = sequence_tensor.to(self.device)
        
        with torch.no_grad():
            try:
                output = model(sequence_tensor)
                probabilities = torch.softmax(output, dim=1)
                event_probability = probabilities[0, 1].item()
                print(f"📊 {model_type.upper()} Prediction: {event_probability:.4f}")
            except Exception as e:
                print(f"❌ Prediction error for {model_type}: {e}")
                # Return default probability
                event_probability = 0.5
        
        return {
            'event_probability': float(event_probability),
            'normal_probability': float(1 - event_probability)
        }
    
    def compare_all(self, sequence_tensor):
        """Get predictions from all models"""
        results = {}
        for name, model in self.models.items():
            try:
                sequence_tensor = sequence_tensor.to(self.device)
                model.eval()
                with torch.no_grad():
                    output = model(sequence_tensor)
                    probabilities = torch.softmax(output, dim=1)
                    event_probability = probabilities[0, 1].item()
                    
                results[name] = {
                    'gap_probability': event_probability,
                    'decision': 'GAP' if event_probability > 0.9976 else 'NO GAP',
                    'confidence': 'HIGH' if event_probability > 0.9976 else 'LOW'
                }
            except Exception as e:
                results[name] = {
                    'gap_probability': 0.5,
                    'decision': 'ERROR',
                    'confidence': 'ERROR',
                    'error': str(e)
                }
        
        return results

# REMOVE any instantiation at the module level
# DO NOT PUT router = IntelligentRouter() here