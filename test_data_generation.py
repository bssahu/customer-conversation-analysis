#!/usr/bin/env python3
"""
Simple test script for data generation
"""

import os
import sys
import json

# Create necessary directories
os.makedirs('data', exist_ok=True)
os.makedirs('logs', exist_ok=True)

# Add src to path
sys.path.append('src')

def test_basic_data_generation():
    """Test basic data generation without complex dependencies"""
    try:
        print("🧪 Testing basic data generation...")
        
        # Import the data generator
        from data_generator import ConversationDataGenerator
        
        # Create minimal config
        config = {
            'num_conversations': 100,  # Small number for testing
            'min_messages_per_conversation': 3,
            'max_messages_per_conversation': 8,
            'conversation_topics': ['product_inquiry', 'technical_support', 'billing_issue']
        }
        
        print("✅ Data generator imported successfully")
        
        # Create generator instance
        generator = ConversationDataGenerator(config)
        print("✅ Generator instance created")
        
        # Generate a small dataset
        print("🔄 Generating 100 test conversations...")
        conversations = generator.generate_dataset()
        
        print(f"✅ Generated {len(conversations)} conversations")
        
        # Test summary generation
        summary = generator.get_conversation_summary(conversations)
        print("✅ Summary generated successfully")
        
        # Display summary
        print("\n📊 DATA SUMMARY:")
        print(f"   Total Conversations: {summary['total_conversations']}")
        print(f"   Total Messages: {summary['total_messages']}")
        print(f"   Total Duration: {summary['total_duration_hours']:.2f} hours")
        print(f"   Average Satisfaction: {summary['average_satisfaction']:.2f}/5.0")
        
        # Save data
        print("\n💾 Saving data...")
        generator.save_to_json(conversations, "test_conversations.json")
        generator.save_to_csv(conversations, "test_conversations.csv")
        
        # Save summary
        with open("data/test_data_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        print("✅ Data saved successfully!")
        print(f"📁 Check the 'data/' directory for generated files")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 This usually means some dependencies are missing.")
        print("   Try: pip install -r requirements.txt")
        return False
        
    except Exception as e:
        print(f"❌ Error during data generation: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("CUSTOMER CONVERSATION DATA GENERATION TEST")
    print("=" * 60)
    
    success = test_basic_data_generation()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 Data generation test completed successfully!")
        print("\nNext steps:")
        print("1. Check the generated data in the 'data/' directory")
        print("2. Run: python src/main.py --generate-data")
        print("3. Or run the full pipeline: python src/main.py --full-pipeline")
    else:
        print("⚠️  Data generation test failed.")
        print("\nTroubleshooting:")
        print("1. Check if all required files are present")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Check Python version (3.8+ required)")
    
    print("=" * 60)
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
