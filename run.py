#!/usr/bin/env python3
"""
Quick setup and run script
"""
import os
import sys

def check_files():
    print("🔍 Checking required files...")
    
    files = [
        'app.py',
        'spectral_router.py',
        'templates/index.html',
        'requirements.txt'
    ]
    
    all_good = True
    for file in files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - MISSING")
            all_good = False
    
    if not os.path.exists('sample_data.csv'):
        print("⚠️ sample_data.csv not found, will create automatically")
    
    return all_good

def main():
    print("=" * 60)
    print("🚀 Liquidity Gap Detector - Quick Setup")
    print("=" * 60)
    
    if not check_files():
        print("\n❌ Missing required files. Please create them first.")
        return
    
    print("\n📦 Checking dependencies...")
    try:
        import flask
        import torch
        import numpy
        import pandas
        import scipy
        print("✅ All dependencies are installed")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Run: pip install -r requirements.txt")
        return
    
    print("\n🤖 Starting the system...")
    print("=" * 60)
    
    # Import and run the app
    from app import app
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == "__main__":
    main()