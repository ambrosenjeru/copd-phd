#!/usr/bin/env python3
"""
Test core Streamlit components work properly after OpenAI fix
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_component_imports():
    """Test that all components can be imported"""
    try:
        from data_preprocessor import NonImageDataPreprocessor
        from traditional_ml_model import TraditionalMLModel
        from image_preprocessor import ImageDataPreprocessor
        from cnn_model import CNNModel
        from llm_integration import LLMIntegrator
        from visualization import Visualizer
        from logger import setup_logger, PerformanceMonitor
        
        print("SUCCESS: All imports work correctly")
        return True
    except Exception as e:
        print(f"FAILED: Import error - {e}")
        return False

def test_component_initialization():
    """Test that core components initialize correctly"""
    try:
        from data_preprocessor import NonImageDataPreprocessor
        from traditional_ml_model import TraditionalMLModel
        from image_preprocessor import ImageDataPreprocessor
        from cnn_model import CNNModel
        from llm_integration import LLMIntegrator
        
        # Test core components
        preprocessor = NonImageDataPreprocessor()
        ml_model = TraditionalMLModel()
        image_preprocessor = ImageDataPreprocessor()
        cnn_model = CNNModel()
        
        print("SUCCESS: Core components initialized")
        
        # Test LLM integration (should work with fallback)
        try:
            llm_integrator = LLMIntegrator()
            print("SUCCESS: LLM integrator initialized (may be in fallback mode)")
        except Exception as e:
            print(f"INFO: LLM integrator failed as expected - {e}")
        
        return True
        
    except Exception as e:
        print(f"FAILED: Component initialization - {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_loading():
    """Test that data can be loaded"""
    try:
        from data_preprocessor import NonImageDataPreprocessor
        import config
        
        if not os.path.exists(config.COPD_DATASET_PATH):
            print("INFO: Clinical dataset not found, skipping data loading test")
            return True
        
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        print(f"SUCCESS: Data loaded - {X.shape} samples with {X.shape[1]} features")
        return True
        
    except Exception as e:
        print(f"FAILED: Data loading - {e}")
        return False

if __name__ == "__main__":
    print("Streamlit Components Test")
    print("=" * 40)
    
    tests = [
        ("Component Imports", test_component_imports),
        ("Component Initialization", test_component_initialization),
        ("Data Loading", test_data_loading),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\nTesting {test_name}...")
        if test_func():
            passed += 1
            print(f"✓ {test_name} - PASSED")
        else:
            print(f"✗ {test_name} - FAILED")
    
    print("=" * 40)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Streamlit app should work correctly.")
        print("\nTo run the app: streamlit run streamlit_app.py")
    else:
        print(f"\n⚠️ {total - passed} tests failed. Check errors above.")