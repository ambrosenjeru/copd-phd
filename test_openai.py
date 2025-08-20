#!/usr/bin/env python3
"""
Quick test for OpenAI integration to diagnose the specific error.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from dotenv import load_dotenv
load_dotenv()

def test_openai_versions():
    """Test different OpenAI initialization methods"""
    
    print("Testing OpenAI Integration...")
    
    try:
        import openai
        print(f"✅ OpenAI library version: {openai.__version__}")
    except Exception as e:
        print(f"❌ Failed to import OpenAI: {e}")
        return False
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ No OpenAI API key found in environment")
        return False
    
    print("✅ API key found")
    
    # Test Method 1: New client with environment variable
    try:
        os.environ['OPENAI_API_KEY'] = api_key
        client = openai.OpenAI()
        print("✅ Method 1: New client with env var - SUCCESS")
        
        # Test a simple API call
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # Use cheaper model for testing
            messages=[
                {"role": "system", "content": "You are a test assistant."},
                {"role": "user", "content": "Say 'Hello, test successful!'"}
            ],
            max_tokens=50,
            temperature=0.1
        )
        print("✅ API call successful:", response.choices[0].message.content)
        return True
        
    except Exception as e:
        print(f"❌ Method 1 failed: {e}")
    
    # Test Method 2: New client with explicit API key
    try:
        client = openai.OpenAI(api_key=api_key)
        print("✅ Method 2: New client with explicit key - SUCCESS")
        return True
    except Exception as e:
        print(f"❌ Method 2 failed: {e}")
    
    # Test Method 3: Legacy API
    try:
        openai.api_key = api_key
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a test assistant."},
                {"role": "user", "content": "Say 'Hello, legacy API!'"}
            ],
            max_tokens=50,
            temperature=0.1
        )
        print("✅ Method 3: Legacy API - SUCCESS")
        print("✅ Legacy API call successful:", response.choices[0].message.content)
        return True
    except Exception as e:
        print(f"❌ Method 3 failed: {e}")
    
    return False

def test_llm_integrator():
    """Test the LLM integrator class"""
    
    try:
        from llm_integration import LLMIntegrator
        
        print("\n🧪 Testing LLMIntegrator class...")
        integrator = LLMIntegrator()
        print("✅ LLMIntegrator initialized successfully")
        
        # Test with dummy data
        dummy_results = {
            'Random Forest': {
                'test_accuracy': 0.85,
                'test_roc_auc': 0.90
            }
        }
        
        print("🤖 Testing ML interpretation...")
        result = integrator.interpret_ml_results(dummy_results)
        
        if "Error" not in result:
            print("✅ ML interpretation successful")
            print(f"📝 Response preview: {result[:100]}...")
            return True
        else:
            print(f"❌ ML interpretation failed: {result}")
            return False
            
    except Exception as e:
        print(f"❌ LLMIntegrator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("OpenAI Integration Diagnostic Test")
    print("=" * 50)
    
    success1 = test_openai_versions()
    success2 = test_llm_integrator()
    
    print("\n" + "=" * 50)
    if success1 and success2:
        print("🎉 All tests passed! OpenAI integration is working.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        
        print("\n💡 Troubleshooting suggestions:")
        print("1. Check your OpenAI API key is valid and has credits")
        print("2. Update OpenAI library: pip install --upgrade openai")
        print("3. Check internet connectivity")
        print("4. Verify .env file exists with OPENAI_API_KEY=your_key_here")