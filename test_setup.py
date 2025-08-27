#!/usr/bin/env python3
"""
Test script to verify the basic setup and dependencies
"""

import sys
import os

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing module imports...")
    
    try:
        import numpy
        print("✅ numpy imported successfully")
    except ImportError as e:
        print(f"❌ numpy import failed: {e}")
        return False
    
    try:
        import pandas
        print("✅ pandas imported successfully")
    except ImportError as e:
        print(f"❌ pandas import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✅ scikit-learn imported successfully")
    except ImportError as e:
        print(f"❌ scikit-learn import failed: {e}")
        return False
    
    try:
        import qdrant_client
        print("✅ qdrant-client imported successfully")
    except ImportError as e:
        print(f"❌ qdrant-client import failed: {e}")
        return False
    
    try:
        import sentence_transformers
        print("✅ sentence-transformers imported successfully")
    except ImportError as e:
        print(f"❌ sentence-transformers import failed: {e}")
        return False
    
    try:
        import hdbscan
        print("✅ hdbscan imported successfully")
    except ImportError as e:
        print(f"❌ hdbscan import failed: {e}")
        return False
    
    try:
        import umap
        print("✅ umap-learn imported successfully")
    except ImportError as e:
        print(f"❌ umap-learn import failed: {e}")
        return False
    
    return True

def test_data_generation():
    """Test basic data generation functionality"""
    print("\nTesting data generation...")
    
    try:
        # Add src to path
        sys.path.append('src')
        
        from data_generator import ConversationDataGenerator
        
        # Test with minimal config
        config = {
            'num_conversations': 10,
            'min_messages_per_conversation': 3,
            'max_messages_per_conversation': 5,
            'conversation_topics': ['product_inquiry', 'technical_support']
        }
        
        generator = ConversationDataGenerator(config)
        conversations = generator.generate_dataset()
        
        print(f"✅ Generated {len(conversations)} test conversations")
        
        # Test summary generation
        summary = generator.get_conversation_summary(conversations)
        print(f"✅ Generated data summary with {summary['total_conversations']} conversations")
        
        return True
        
    except Exception as e:
        print(f"❌ Data generation test failed: {e}")
        return False

def test_config_loading():
    """Test configuration loading"""
    print("\nTesting configuration loading...")
    
    try:
        import yaml
        
        if os.path.exists('config/config.yaml'):
            with open('config/config.yaml', 'r') as f:
                config = yaml.safe_load(f)
            print("✅ Configuration file loaded successfully")
            print(f"   - Data generation: {config.get('data_generation', {}).get('num_conversations', 'N/A')} conversations")
            print(f"   - Clustering algorithm: {config.get('clustering', {}).get('algorithm', 'N/A')}")
            print(f"   - Vector store: {config.get('vector_store', {}).get('qdrant', {}).get('host', 'N/A')}")
            return True
        else:
            print("❌ Configuration file not found")
            return False
            
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_directory_structure():
    """Test if required directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = ['src', 'config', 'docker', 'reports', 'data']
    
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ {directory}/ directory exists")
        else:
            print(f"❌ {directory}/ directory missing")
            return False
    
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("CUSTOMER CONVERSATION ANALYSIS - SETUP TEST")
    print("=" * 60)
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Configuration Loading", test_config_loading),
        ("Module Imports", test_imports),
        ("Data Generation", test_data_generation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🧪 Running: {test_name}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed")
    
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Setup is ready.")
        print("\nNext steps:")
        print("1. Set up your environment variables (see env.example)")
        print("2. Start Qdrant: docker-compose up -d qdrant")
        print("3. Run the analysis: python src/main.py --full-pipeline")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check if all required files are present")
        print("3. Verify Python version (3.8+ required)")
    
    print("=" * 60)
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

