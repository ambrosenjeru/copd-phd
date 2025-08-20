#!/usr/bin/env python3
"""
Simple OpenAI integration test without Unicode characters
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from dotenv import load_dotenv
load_dotenv()

def test_llm_integrator():
    """Test the LLM integrator class"""
    
    try:
        from llm_integration import LLMIntegrator
        
        print("Testing LLMIntegrator class...")
        integrator = LLMIntegrator()
        print("SUCCESS: LLMIntegrator initialized")
        
        # Test with dummy data in the expected format
        dummy_results = {
            'Random Forest': {
                'accuracy': 0.85,
                'roc_auc': 0.90
            }
        }
        
        print("Testing ML interpretation...")
        result = integrator.interpret_ml_results(dummy_results)
        
        if "Error" not in result:
            print("SUCCESS: ML interpretation completed")
            print(f"Response preview: {result[:100]}...")
            return True
        else:
            print(f"FAILED: ML interpretation - {result}")
            return False
            
    except Exception as e:
        print(f"FAILED: LLMIntegrator test - {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("OpenAI Integration Test")
    print("=" * 40)
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("ERROR: No OpenAI API key found")
        print("Please check your .env file")
        sys.exit(1)
    
    print("API key found")
    
    # Test integrator
    success = test_llm_integrator()
    
    print("=" * 40)
    if success:
        print("ALL TESTS PASSED!")
    else:
        print("TESTS FAILED - check output above")