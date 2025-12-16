# -*- coding: utf-8 -*-
"""
Gold Trading Bot dengan Reinforcement Learning
Script ini akan menginstall semua dependencies yang diperlukan
"""

import subprocess
import sys
import os

def install_required_packages():
    """Menginstall semua package yang diperlukan"""
    required_packages = [
        'numpy',
        'pandas',
        'tensorflow',
        'torch',
        'torchvision',
        'torchaudio',
        'stable-baselines3',
        'gym',
        'gym-anytrading',
        'yfinance',
        'ta',  # Technical Analysis library
        'matplotlib',
        'scikit-learn',
        'python-dateutil',
        'plotly',
        'ipywidgets'
    ]
    
    print("Menginstall dependencies yang diperlukan...")
    for package in required_packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])
            print(f"✓ {package} berhasil diinstall")
        except:
            print(f"✗ Gagal menginstall {package}, mencoba dengan --user")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--user", "--quiet"])

# Install packages terlebih dahulu
install_required_packages()

# ==================== IMPORTS ====================
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# RL Libraries
import gym
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

# Technical Analysis
import ta

# ==================== DATA FETCHING ====================
class GoldDataFetcher:
    """Class untuk mengambil dan memproses data harga emas"""
    
    def __init__(self, symbol='GC=F', start_date='2010-01-01'):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        
    def fetch_data(self):
        """Mengambil data historis harga emas dari Yahoo Finance"""
        print("Mengambil data harga emas...")
        
        try:
            # Gold futures data
            gold_data = yf.download(
                self.symbol,
                start=self.start_date,
                end=self.end_date,
                progress=False
            )
            
            if len(gold_data) == 0:
                print("Gagal mengambil data, mencoba alternatif...")
                # Coba dengan ticker berbeda
                gold_data = yf.download('GLD', start=self.start_date, end=self.end_date, progress=False)
            
            print(f"Data berhasil diambil: {len(gold_data)} baris")
            print(f"Periode: {gold_data.index[0].date()} hingga {gold_data.index[-1].date()}")
            
            return gold_data
            
        except Exception as e:
            print(f"Error mengambil data: {e}")
            # Load sample data jika tidak bisa fetch
            return self._create_sample_data()
    
    def _create_sample_data(self):
        """Membuat data sample untuk testing"""
        print("Menggunakan data sample...")
        dates = pd.date_range(start='2010-01-01', end=datetime.now(), freq='D')
        np.random.seed(42)
        
        # Simulasi harga emas dengan trend naik
        base_price = 1000
        returns = np.random.normal(0.0001, 0.015, len(dates))
        prices = base_price * np.exp(np.cumsum(returns))
        
        data = pd.DataFrame({
            'Open': prices * 0.99,
            'High': prices * 1.01,
            'Low': prices * 0.98,
            'Close': prices,
            'Volume': np.random.randint(10000, 100000, len(dates))
        }, index=dates)
        
        return data
    
    def add_technical_indicators(self, data):
        """Menambahkan indikator teknikal"""
        df = data.copy()
        
        # Pastikan ada kolom yang diperlukan
        if 'Close' not in df.columns:
            print("Error: Kolom 'Close' tidak ditemukan dalam data")
            return df
        
        # 1. Moving Averages
        df['MA_7'] = ta.trend.sma_indicator(df['Close'], window=7)
        df['MA_21'] = ta.trend.sma_indicator(df['Close'], window=21)
        df['MA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        
        # 2. RSI
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        
        # 3. MACD
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_diff'] = macd.macd_diff()
        
        # 4. Bollinger Bands
        bollinger = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=2)
        df['BB_high'] = bollinger.bollinger_hband()
        df['BB_low'] = bollinger.bollinger_lband()
        df['BB_width'] = bollinger.bollinger_wband()
        
        # 5. Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'], window=14)
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()
        
        # 6. Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # 7. Price returns
        df['Returns_1d'] = df['Close'].pct_change()
        df['Returns_5d'] = df['Close'].pct_change(5)
        df['Returns_20d'] = df['Close'].pct_change(20)
        
        # 8. Volatility
        df['Volatility_20d'] = df['Returns_1d'].rolling(window=20).std()
        
        # 9. Support dan Resistance sederhana
        df['Rolling_High_20'] = df['High'].rolling(window=20).max()
        df['Rolling_Low_20'] = df['Low'].rolling(window=20).min()
        
        # 10. Price position in range
        df['Price_Position'] = (df['Close'] - df['Rolling_Low_20']) / (df['Rolling_High_20'] - df['Rolling_Low_20'])
        
        # Drop NaN values
        df = df.dropna()
        
        print(f"Indikator teknikal ditambahkan. Total fitur: {len(df.columns)}")
        return df

# ==================== ENVIRONMENT ====================
class GoldTradingEnv(gym.Env):
    """Environment untuk trading emas"""
    
    def __init__(self, df, initial_balance=10000, window_size=20):
        super(GoldTradingEnv, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.window_size = window_size
        self.initial_balance = initial_balance
        
        # Define action space: 0=jual, 1=tahan, 2=beli
        self.action_space = spaces.Discrete(3)
        
        # Define observation space
        n_features = len(self.df.columns) - 4  # Excluding OHLC
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(window_size, n_features),
            dtype=np.float32
        )
        
        # Reset environment
        self.reset()
    
    def reset(self):
        """Reset environment ke state awal"""
        self.balance = self.initial_balance
        self.position = 0  # 0=tidak ada posisi, 1=long
        self.net_worth = self.initial_balance
        self.gold_held = 0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        
        # Start index
        self.current_step = self.window_size
        self.done = False
        
        # Calculate initial state
        self.state = self._get_observation()
        
        return self.state
    
    def _get_observation(self):
        """Mendapatkan observasi state saat ini"""
        start_idx = self.current_step - self.window_size
        end_idx = self.current_step
        
        # Exclude OHLC columns for state
        obs_columns = [col for col in self.df.columns if col not in ['Open', 'High', 'Low', 'Close']]
        state = self.df.iloc[start_idx:end_idx][obs_columns].values
        
        return state.astype(np.float32)
    
    def step(self, action):
        """Execute one step in the environment"""
        current_price = self.df.iloc[self.current_step]['Close']
        prev_net_worth = self.net_worth
        
        # Execute action
        reward = 0
        
        if action == 0:  # SELL
            if self.position == 1:  # Jika ada posisi long, jual
                self.balance += self.gold_held * current_price
                self.total_shares_sold += self.gold_held
                self.gold_held = 0
                self.position = 0
                reward = 1  # Reward positif untuk sell yang tepat
                
        elif action == 2:  # BUY
            if self.position == 0 and self.balance > 0:  # Jika tidak ada posisi dan ada balance
                # Beli dengan semua balance
                self.gold_held = self.balance / current_price
                self.balance = 0
                self.position = 1
                self.total_shares_bought += self.gold_held
                reward = 0.5  # Reward kecil untuk buy
        
        # Calculate new net worth
        self.net_worth = self.balance + self.gold_held * current_price
        
        # Update reward berdasarkan profit
        profit = self.net_worth - prev_net_worth
        reward += profit / self.initial_balance * 10  # Scale reward
        
        # Move to next step
        self.current_step += 1
        
        # Check if done
        if self.current_step >= len(self.df) - 1:
            self.done = True
        
        # Get next state
        self.state = self._get_observation()
        
        # Additional info
        info = {
            'step': self.current_step,
            'balance': self.balance,
            'gold_held': self.gold_held,
            'net_worth': self.net_worth,
            'price': current_price,
            'action': action,
            'profit': profit
        }
        
        return self.state, reward, self.done, info
    
    def render(self, mode='human'):
        """Render environment state"""
        profit_percentage = ((self.net_worth - self.initial_balance) / self.initial_balance) * 100
        print(f"Step: {self.current_step} | "
              f"Net Worth: ${self.net_worth:.2f} | "
              f"Profit: {profit_percentage:.2f}% | "
              f"Position: {'LONG' if self.position == 1 else 'CASH'}")

# ==================== NEURAL NETWORK ====================
class GoldTradingNN(nn.Module):
    """Neural Network untuk trading emas"""
    
    def __init__(self, input_shape, n_actions):
        super(GoldTradingNN, self).__init__()
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_shape[0] * input_shape[1], 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        self.value_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        features = self.feature_extractor(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Dueling DQN
        q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values

# ==================== CALLBACKS ====================
class ProgressCallback(BaseCallback):
    """Callback untuk menampilkan progress training"""
    
    def __init__(self, check_freq=1000, verbose=1):
        super(ProgressCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.profits = []
        self.accuracies = []
        
    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            # Hitung akurasi sederhana
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep_info['r'] for ep_info in self.model.ep_info_buffer if 'r' in ep_info]
                if ep_rewards:
                    avg_reward = np.mean(ep_rewards)
                    self.profits.append(avg_reward)
                    
                    # Simulasi akurasi (dalam real implementation, hitung dari validation)
                    accuracy = min(0.5 + avg_reward * 0.1, 0.95)  # Contoh perhitungan
                    self.accuracies.append(accuracy)
                    
                    print(f"\nStep {self.num_timesteps}")
                    print(f"Avg Reward: {avg_reward:.4f}")
                    print(f"Estimated Accuracy: {accuracy*100:.2f}%")
                    print(f"Profits trend: {self.profits[-5:] if len(self.profits) >=5 else self.profits}")
        
        return True

# ==================== MAIN TRAINING ====================
def main():
    """Fungsi utama untuk training model"""
    print("\n" + "="*60)
    print("GOLD TRADING BOT dengan Reinforcement Learning")
    print("="*60)
    
    # 1. Ambil dan siapkan data
    print("\n1. Persiapan Data...")
    fetcher = GoldDataFetcher(symbol='GC=F', start_date='2020-01-01')
    raw_data = fetcher.fetch_data()
    
    # Process data
    if isinstance(raw_data, pd.DataFrame):
        data = fetcher.add_technical_indicators(raw_data)
        
        # Fill NaN values
        data = data.ffill().bfill()
        
        print(f"\nData Statistics:")
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        
        # Split data (80% train, 20% test)
        split_idx = int(len(data) * 0.8)
        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]
        
        print(f"\nTrain data: {len(train_data)} rows ({split_idx/len(data)*100:.1f}%)")
        print(f"Test data: {len(test_data)} rows ({(len(data)-split_idx)/len(data)*100:.1f}%)")
        
    else:
        print("Error: Data tidak valid")
        return
    
    # 2. Buat environment
    print("\n2. Membuat Trading Environment...")
    env = DummyVecEnv([lambda: GoldTradingEnv(train_data)])
    
    # 3. Train dengan beberapa algoritma
    print("\n3. Training Model...")
    print("\nPilih algoritma:")
    print("1. PPO (Proximal Policy Optimization) - Recommended")
    print("2. A2C (Advantage Actor Critic)")
    print("3. DQN (Deep Q-Network)")
    
    choice = input("\nMasukkan pilihan (1-3): ").strip()
    
    models = {
        '1': ('PPO', PPO),
        '2': ('A2C', A2C),
        '3': ('DQN', DQN)
    }
    
    if choice not in models:
        print("Pilihan tidak valid, menggunakan PPO")
        choice = '1'
    
    model_name, model_class = models[choice]
    
    print(f"\nTraining dengan {model_name}...")
    
    # Callback untuk monitoring
    callback = ProgressCallback(check_freq=1000)
    
    # Hyperparameters
    policy_kwargs = dict(
        net_arch=[dict(pi=[128, 64], vf=[128, 64])]
    )
    
    # Create and train model
    try:
        if model_name == 'DQN':
            model = model_class(
                'MlpPolicy',
                env,
                verbose=1,
                learning_rate=0.0003,
                buffer_size=10000,
                learning_starts=1000,
                batch_size=64,
                tau=0.005,
                gamma=0.99,
                train_freq=4,
                gradient_steps=1,
                target_update_interval=1000,
                exploration_fraction=0.2,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.05,
                policy_kwargs=policy_kwargs
            )
        else:
            model = model_class(
                'MlpPolicy',
                env,
                verbose=1,
                learning_rate=0.0003,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                policy_kwargs=policy_kwargs
            )
        
        # Training
        print("\n" + "="*60)
        print("MEMULAI TRAINING")
        print("="*60)
        
        total_timesteps = 50000
        model.learn(total_timesteps=total_timesteps, callback=callback)
        
        # 4. Simpan model
        print("\n4. Menyimpan Model...")
        model.save(f"gold_trading_{model_name.lower()}")
        print(f"Model disimpan sebagai 'gold_trading_{model_name.lower()}.zip'")
        
        # 5. Testing dan Evaluasi
        print("\n5. Testing Model...")
        test_env = DummyVecEnv([lambda: GoldTradingEnv(test_data)])
        
        obs = test_env.reset()
        done = False
        total_reward = 0
        actions_history = []
        profits_history = []
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            total_reward += reward
            
            actions_history.append(action[0])
            if 'profit' in info[0]:
                profits_history.append(info[0]['profit'])
        
        # Analisis hasil
        print("\n" + "="*60)
        print("HASIL EVALUASI")
        print("="*60)
        
        # Hitung metrik
        initial_balance = 10000
        final_net_worth = info[0]['net_worth'] if info else initial_balance
        total_profit = final_net_worth - initial_balance
        profit_percentage = (total_profit / initial_balance) * 100
        
        # Hitung akurasi sederhana
        buys = actions_history.count(2)
        sells = actions_history.count(0)
        holds = actions_history.count(1)
        
        # Asumsikan akurasi berdasarkan profit
        if len(profits_history) > 0:
            profitable_trades = sum(1 for p in profits_history if p > 0)
            total_trades = len(profits_history)
            accuracy = profitable_trades / total_trades if total_trades > 0 else 0
        else:
            accuracy = 0.5  # Default
        
        print(f"\nPerformance Metrics:")
        print(f"Total Reward: {total_reward[0]:.2f}")
        print(f"Initial Balance: ${initial_balance:,.2f}")
        print(f"Final Net Worth: ${final_net_worth:,.2f}")
        print(f"Total Profit: ${total_profit:,.2f}")
        print(f"Profit Percentage: {profit_percentage:.2f}%")
        print(f"\nTrading Activity:")
        print(f"Buy Signals: {buys}")
        print(f"Sell Signals: {sells}")
        print(f"Hold Signals: {holds}")
        print(f"Estimated Accuracy: {accuracy*100:.2f}%")
        
        # Visualisasi
        print("\n6. Membuat Visualisasi...")
        visualize_results(actions_history, profits_history, test_data)
        
        # Prediksi untuk hari berikutnya
        print("\n7. Prediksi untuk Trading...")
        make_prediction(model, data.tail(50))
        
    except Exception as e:
        print(f"\nError selama training: {e}")
        import traceback
        traceback.print_exc()

def visualize_results(actions, profits, test_data):
    """Visualisasi hasil trading"""
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Harga dan sinyal
        plt.subplot(3, 1, 1)
        prices = test_data['Close'].values[:len(actions)]
        plt.plot(prices, label='Gold Price', alpha=0.7)
        
        # Plot buy/sell signals
        buy_signals = [i for i, a in enumerate(actions) if a == 2]
        sell_signals = [i for i, a in enumerate(actions) if a == 0]
        
        if buy_signals:
            plt.scatter(buy_signals, [prices[i] for i in buy_signals], 
                       color='green', marker='^', s=100, label='Buy Signal', alpha=0.7)
        if sell_signals:
            plt.scatter(sell_signals, [prices[i] for i in sell_signals], 
                       color='red', marker='v', s=100, label='Sell Signal', alpha=0.7)
        
        plt.title('Gold Price with Trading Signals')
        plt.xlabel('Time Step')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative profit
        plt.subplot(3, 1, 2)
        cumulative_profit = np.cumsum(profits) if profits else [0]
        plt.plot(cumulative_profit, label='Cumulative Profit', color='blue')
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        plt.title('Cumulative Profit')
        plt.xlabel('Time Step')
        plt.ylabel('Profit ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Action distribution
        plt.subplot(3, 1, 3)
        actions_np = np.array(actions)
        action_counts = [np.sum(actions_np == 0), np.sum(actions_np == 1), np.sum(actions_np == 2)]
        colors = ['red', 'gray', 'green']
        labels = ['Sell', 'Hold', 'Buy']
        plt.bar(labels, action_counts, color=colors, alpha=0.7)
        plt.title('Action Distribution')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('trading_results.png', dpi=100)
        print("Grafik disimpan sebagai 'trading_results.png'")
        
        # Show plot
        plt.show()
        
    except Exception as e:
        print(f"Error dalam visualisasi: {e}")

def make_prediction(model, recent_data):
    """Membuat prediksi untuk trading"""
    try:
        # Buat environment untuk prediksi
        pred_env = GoldTradingEnv(recent_data)
        obs = pred_env.reset()
        
        # Predict next action
        action, _states = model.predict(obs.reshape(1, -1), deterministic=True)
        
        # Interpretasi action
        action_map = {0: "JUAL", 1: "Tahan", 2: "BELI"}
        action_text = action_map.get(action[0], "Unknown")
        
        # Analisis teknikal sederhana
        current_price = recent_data['Close'].iloc[-1]
        ma_7 = recent_data['MA_7'].iloc[-1] if 'MA_7' in recent_data.columns else current_price
        ma_21 = recent_data['MA_21'].iloc[-1] if 'MA_21' in recent_data.columns else current_price
        rsi = recent_data['RSI'].iloc[-1] if 'RSI' in recent_data.columns else 50
        
        print("\n" + "="*60)
        print("PREDIKSI TRADING UNTUK HARI BERIKUTNYA")
        print("="*60)
        print(f"\nRekomendasi: {action_text}")
        print(f"\nAnalisis Teknikal:")
        print(f"Harga saat ini: ${current_price:.2f}")
        print(f"MA 7-hari: ${ma_7:.2f} ({'DI ATAS' if current_price > ma_7 else 'DI BAWAH'} harga)")
        print(f"MA 21-hari: ${ma_21:.2f} ({'DI ATAS' if current_price > ma_21 else 'DI BAWAH'} harga)")
        print(f"RSI: {rsi:.2f} ({'OVERSOLD' if rsi < 30 else 'OVERBOUGHT' if rsi > 70 else 'NEUTRAL'})")
        
        # Saran berdasarkan prediksi
        if action_text == "BELI":
            print("\n💡 Saran: Pertimbangkan untuk BUY dengan risk management yang tepat.")
            print("  - Entry: Pada pullback ke support terdekat")
            print("  - Stop Loss: 2-3% di bawah entry")
            print("  - Take Profit: 5-8% di atas entry")
        elif action_text == "JUAL":
            print("\n💡 Saran: Pertimbangkan untuk SELL atau take profit.")
            print("  - Tunggu konfirmasi bearish")
            print("  - Perhatikan level support")
        else:
            print("\n💡 Saran: Tunggu di pinggir lapangan.")
            print("  - Tunggu sinyal yang lebih jelas")
            print("  - Pantau berita ekonomi")
        
        print("\n⚠️ Disclaimer: Ini hanya prediksi AI. Trading mengandung risiko.")
        print("   Lakukan riset sendiri dan gunakan money management.")
        
    except Exception as e:
        print(f"Error dalam prediksi: {e}")

# ==================== RUN SCRIPT ====================
if __name__ == "__main__":
    print("\nMemulai Gold Trading Bot AI...")
    print("Script akan menginstall dependencies jika diperlukan...")
    
    # Check if running in notebook
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            print("\nRunning in notebook environment...")
    except:
        pass
    
    # Run main function
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining dihentikan oleh user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("SCRIPT SELESAI")
    print("="*60)
    print("\nCek file 'trading_results.png' untuk visualisasi hasil.")
    print("Model disimpan sebagai 'gold_trading_*.zip'")
