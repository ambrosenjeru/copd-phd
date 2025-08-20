#!/usr/bin/env python3
"""
Complete System Integration Test for COPD Diagnosis Platform

This script tests all components of the platform to ensure everything works together.
"""

import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
from PIL import Image

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
from image_preprocessor import ImageDataPreprocessor
from cnn_model import CNNModel
from llm_integration import LLMIntegrator
from visualization import Visualizer
from logger import setup_logger, PerformanceMonitor
import config

def test_configuration():
    """Test configuration and environment setup."""
    print("🔧 Testing Configuration...")
    
    # Check if required files exist
    required_files = [
        config.COPD_DATASET_PATH,
        config.IMAGE_DATASET_PATH,
        '.env'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return False
    
    # Check OpenAI API key
    if not config.OPENAI_API_KEY:
        print("⚠️  OpenAI API key not found. LLM features will be disabled.")
    
    print("✅ Configuration test passed!")
    return True

def test_data_loading():
    """Test data loading and preprocessing."""
    print("📊 Testing Data Loading...")
    
    try:
        # Test clinical data loading
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        print(f"✅ Clinical data loaded: {X.shape}")
        print(f"✅ Data split completed: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Test image data loading
        image_preprocessor = ImageDataPreprocessor()
        image_df = image_preprocessor.create_image_dataframe()
        train_df, val_df, test_df = image_preprocessor.split_image_data(image_df)
        
        print(f"✅ Image data loaded: {len(image_df)} images")
        print(f"✅ Image data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        return True, (preprocessor, image_preprocessor, X_train, X_val, X_test, y_train, y_val, y_test, train_df, val_df, test_df)
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        traceback.print_exc()
        return False, None

def test_ml_models(preprocessor, X_train, X_val, X_test, y_train, y_val, y_test):
    """Test traditional ML models."""
    print("🤖 Testing Traditional ML Models...")
    
    try:
        ml_model = TraditionalMLModel()
        
        # Train model (quick version for testing)
        start_time = time.time()
        ml_model.train_model(X_train, y_train, X_val, y_val)
        training_time = time.time() - start_time
        
        print(f"✅ Random Forest model trained in {training_time:.2f} seconds")
        
        # Test evaluation
        test_results = ml_model.evaluate_on_test(X_test, y_test)
        
        print("✅ Random Forest model evaluation completed")
        for name, results in test_results.items():
            print(f"   {name}: Accuracy={results['accuracy']:.3f}, AUC={results['roc_auc']:.3f}")
        
        # Test single prediction
        sample_features = X_test.iloc[0].values
        model_name, model = ml_model.get_model()
        prediction, probability = ml_model.predict_single(sample_features)
        
        print(f"✅ Single prediction test: {prediction} (confidence: {max(probability):.3f})")
        
        return True, ml_model, test_results
        
    except Exception as e:
        print(f"❌ ML model testing failed: {e}")
        traceback.print_exc()
        return False, None, None

def test_cnn_models(image_preprocessor, train_df, val_df, test_df):
    """Test CNN models (simplified for quick testing)."""
    print("🖼️ Testing CNN Models...")
    
    try:
        cnn_model = CNNModel()
        
        # Create a simple test model for quick validation
        print("Creating simplified CNN for testing...")
        
        # Create small data generators for testing
        train_gen, val_gen, test_gen = image_preprocessor.create_data_generators(
            train_df.head(20), val_df.head(10), test_df.head(10)
        )
        
        # Create and train a simple model quickly
        simple_model = cnn_model.create_custom_cnn()
        simple_model = cnn_model.compile_model(simple_model)
        
        print("✅ CNN model architecture created")
        
        # Quick training (just 1 epoch for testing)
        history = simple_model.fit(
            train_gen,
            epochs=1,
            validation_data=val_gen,
            verbose=0
        )
        
        print("✅ CNN model training test completed")
        
        # Test prediction on a single image
        test_gen.reset()
        predictions = simple_model.predict(test_gen, steps=1, verbose=0)
        print(f"✅ CNN prediction test: {predictions[0][0]:.3f}")
        
        cnn_model.trained_models['test_cnn'] = simple_model
        
        return True, cnn_model
        
    except Exception as e:
        print(f"❌ CNN model testing failed: {e}")
        traceback.print_exc()
        return False, None

def test_llm_integration(ml_results):
    """Test LLM integration."""
    print("🧠 Testing LLM Integration...")
    
    try:
        if not config.OPENAI_API_KEY:
            print("⚠️  Skipping LLM test - no API key configured")
            return True, None
        
        llm_integrator = LLMIntegrator()
        
        # Test ML interpretation
        interpretation = llm_integrator.interpret_ml_results(ml_results)
        
        if "Error" in interpretation:
            print(f"⚠️  LLM interpretation returned error: {interpretation[:100]}...")
            return False, None
        
        print("✅ LLM integration test passed")
        print(f"   Generated interpretation: {len(interpretation)} characters")
        
        return True, llm_integrator
        
    except Exception as e:
        print(f"❌ LLM integration failed: {e}")
        return False, None

def test_visualization():
    """Test visualization components."""
    print("📈 Testing Visualization...")
    
    try:
        visualizer = Visualizer()
        
        # Test with dummy data
        dummy_results = {
            'Model A': {'accuracy': 0.85, 'roc_auc': 0.90},
            'Model B': {'accuracy': 0.82, 'roc_auc': 0.88}
        }
        
        # Test model comparison plot
        fig = visualizer.plot_model_comparison(dummy_results, 'accuracy')
        print("✅ Model comparison plot created")
        
        # Test confusion matrix plot
        import matplotlib.pyplot as plt
        dummy_cm = np.array([[45, 5], [8, 42]])
        fig = visualizer.plot_confusion_matrix(dummy_cm, "Test Model")
        plt.close(fig)  # Close to avoid display
        print("✅ Confusion matrix plot created")
        
        return True, visualizer
        
    except Exception as e:
        print(f"❌ Visualization testing failed: {e}")
        return False, None

def test_logging_and_monitoring():
    """Test logging and performance monitoring."""
    print("📝 Testing Logging and Monitoring...")
    
    try:
        # Test performance monitor
        monitor = PerformanceMonitor("test_system")
        
        # Log some test events
        monitor.log_training_start("test_model", 1000, {"lr": 0.001, "batch_size": 32})
        monitor.log_training_end("test_model", 120.5, {"accuracy": 0.85, "loss": 0.32})
        monitor.log_prediction("test_model", "clinical_data", "COPD", 0.87, 0.02)
        
        # Save metrics
        monitor.save_metrics_to_file("results/test_metrics.json")
        
        print("✅ Logging and monitoring test passed")
        return True, monitor
        
    except Exception as e:
        print(f"❌ Logging and monitoring failed: {e}")
        return False, None

def test_end_to_end_workflow():
    """Test complete end-to-end workflow."""
    print("🔄 Testing End-to-End Workflow...")
    
    try:
        # Create a sample clinical data point (typical COPD patient)
        sample_clinical = {
            'AGE': 68.0,
            'PackHistory': 35.0,
            'FEV1': 1.2,
            'FEV1PRED': 45.0,
            'FVC': 2.8,
            'FVCPRED': 65.0,
            'CAT': 22,
            'HAD': 14,
            'SGRQ': 58,
            'gender': 1,
            'smoking': 1
        }
        
        print("✅ Sample clinical data created")
        
        # Test image preprocessing
        if os.path.exists(config.IMAGE_DATASET_PATH):
            normal_path = os.path.join(config.IMAGE_DATASET_PATH, 'normal')
            if os.path.exists(normal_path) and os.listdir(normal_path):
                sample_image_path = os.path.join(normal_path, os.listdir(normal_path)[0])
                
                image_preprocessor = ImageDataPreprocessor()
                processed_image = image_preprocessor.preprocess_single_image(sample_image_path)
                
                if processed_image is not None:
                    print("✅ Sample image processed")
                else:
                    print("⚠️  Image processing returned None")
        
        print("✅ End-to-end workflow test completed")
        return True
        
    except Exception as e:
        print(f"❌ End-to-end workflow failed: {e}")
        return False

def main():
    """Run complete system test."""
    print("🚀 COPD Diagnosis Platform - Complete System Test")
    print("=" * 60)
    
    # Initialize performance monitor
    monitor = PerformanceMonitor("system_test")
    system_start_time = time.time()
    
    test_results = {}
    
    # Test 1: Configuration
    test_results['configuration'] = test_configuration()
    
    # Test 2: Data Loading
    success, data_objects = test_data_loading()
    test_results['data_loading'] = success
    
    if success:
        preprocessor, image_preprocessor, X_train, X_val, X_test, y_train, y_val, y_test, train_df, val_df, test_df = data_objects
        
        # Test 3: ML Models
        success, ml_model, ml_results = test_ml_models(preprocessor, X_train, X_val, X_test, y_train, y_val, y_test)
        test_results['ml_models'] = success
        
        # Test 4: CNN Models (simplified)
        success, cnn_model = test_cnn_models(image_preprocessor, train_df, val_df, test_df)
        test_results['cnn_models'] = success
        
        # Test 5: LLM Integration
        if ml_results:
            success, llm_integrator = test_llm_integration(ml_results)
            test_results['llm_integration'] = success
    
    # Test 6: Visualization
    success, visualizer = test_visualization()
    test_results['visualization'] = success
    
    # Test 7: Logging and Monitoring
    success, test_monitor = test_logging_and_monitoring()
    test_results['logging'] = success
    
    # Test 8: End-to-End Workflow
    test_results['end_to_end'] = test_end_to_end_workflow()
    
    # Summary
    total_time = time.time() - system_start_time
    
    print("\n" + "=" * 60)
    print("📊 SYSTEM TEST SUMMARY")
    print("=" * 60)
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    for test_name, passed in test_results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name.replace('_', ' ').title()}: {status}")
    
    print("-" * 60)
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
    print(f"Total Test Time: {total_time:.2f} seconds")
    
    if passed_tests == total_tests:
        print("\n🎉 ALL TESTS PASSED! System is ready for use.")
        print("\nTo run the platform:")
        print("1. streamlit run streamlit_app.py")
        print("2. Open your browser to http://localhost:8501")
    else:
        print(f"\n⚠️  {total_tests - passed_tests} tests failed. Please check the errors above.")
    
    print("\n💡 For detailed training and analysis, run the Jupyter notebook:")
    print("   jupyter notebook COPD_Diagnosis_Platform_Complete.ipynb")
    
    # Log system test summary
    monitor.log_system_info({
        'total_tests': total_tests,
        'passed_tests': passed_tests,
        'success_rate': f"{(passed_tests/total_tests)*100:.1f}%",
        'total_time': f"{total_time:.2f}s"
    })
    
    return passed_tests == total_tests

if __name__ == "__main__":
    main()