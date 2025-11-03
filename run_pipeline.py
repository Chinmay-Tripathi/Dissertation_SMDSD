#!/usr/bin/env python3
"""
Master execution script for Depression Detection ML Pipeline
Run this script to execute the entire pipeline in correct order
"""

import subprocess
import sys
import os
import time

def run_script(script_name, description):
    """Run a Python script with error handling"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"Running: {script_name}")
    print('='*60)
    
    try:
        start_time = time.time()
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, check=True)
        
        elapsed = time.time() - start_time
        print(f"✅ SUCCESS: {script_name} completed in {elapsed:.2f}s")
        
        if result.stdout:
            print("Output:", result.stdout[-500:])  # Last 500 chars
            
    except subprocess.CalledProcessError as e:
        print(f"❌ ERROR in {script_name}:")
        print(f"Exit code: {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"❌ File not found: {script_name}")
        print("Make sure all required files are in the current directory")
        sys.exit(1)

def check_prerequisites():
    """Check if all required files exist"""
    required_files = [
        'train_df_with_features.csv',
        'dev_df_with_features.csv',
        'preprocessing.py',
        'sentiment_generation.py', 
        'bridge_script.py',
        'sentiment_score_transformation.py',
        'finetuning.py',
        'classification.py'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nPlease ensure all files are present before running the pipeline.")
        sys.exit(1)
    
    print("✅ All required files present")

def main():
    """Execute the complete ML pipeline"""
    
    print("🚀 DEPRESSION DETECTION ML PIPELINE")
    print("===================================")
    
    # Check prerequisites
    check_prerequisites()
    
    # Step 1: Data Preprocessing
    run_script('preprocessing.py', 
               'Data cleaning and text preprocessing')
    
    # Step 2: Sentiment Analysis (requires API key)
    run_script('sentiment_generation.py', 
               'Sentiment and emotion feature generation')
    
    # Step 3: Bridge - Data preparation
    run_script('bridge_script.py', 
               'Data preparation and feature engineering')
    
    # Step 4: Sentiment Feature Transformation
    run_script('sentiment_score_transformation.py', 
               'Attention-based MLP feature extraction')
    
    # Step 5A: Transformer Fine-tuning (parallel track)
    run_script('finetuning.py', 
               'Transformer model fine-tuning')
    
    # Step 5B: Classical ML Classification
    run_script('classification.py', 
               'ML model training and evaluation')
    
    print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Generated outputs:")
    print("- Preprocessed datasets")
    print("- Sentiment analysis features") 
    print("- Fine-tuned transformer models")
    print("- ML classification results")
    print("- Performance metrics and visualizations")

if __name__ == "__main__":
    main()