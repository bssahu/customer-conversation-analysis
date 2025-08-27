"""
Tests for the data generator module
"""

import pytest
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generator import ConversationDataGenerator


class TestConversationDataGenerator:
    """Test cases for ConversationDataGenerator"""
    
    def test_initialization(self):
        """Test that the generator initializes correctly"""
        config = {
            'num_conversations': 100,
            'conversation_topics': ['product_inquiry', 'technical_support']
        }
        
        generator = ConversationDataGenerator(config)
        assert generator.num_conversations == 100
        assert len(generator.topics) == 2
        assert 'product_inquiry' in generator.topics
    
    def test_generate_conversation(self):
        """Test that a single conversation is generated correctly"""
        config = {
            'num_conversations': 10,
            'conversation_topics': ['billing_issue']
        }
        
        generator = ConversationDataGenerator(config)
        conversation = generator.generate_conversation()
        
        # Check required fields
        assert hasattr(conversation, 'id')
        assert hasattr(conversation, 'topic')
        assert hasattr(conversation, 'messages')
        assert hasattr(conversation, 'total_duration_minutes')
        
        # Check topic
        assert conversation.topic == 'billing_issue'
        
        # Check messages
        assert len(conversation.messages) >= 3
        
        # Check duration
        assert conversation.total_duration_minutes > 0
    
    def test_generate_dataset(self):
        """Test that a dataset is generated correctly"""
        config = {
            'num_conversations': 5,
            'conversation_topics': ['product_inquiry']
        }
        
        generator = ConversationDataGenerator(config)
        conversations = generator.generate_dataset()
        
        assert len(conversations) == 5
        assert all(conv.topic == 'product_inquiry' for conv in conversations)
    
    def test_get_conversation_summary(self):
        """Test that summary statistics are generated correctly"""
        config = {
            'num_conversations': 10,
            'conversation_topics': ['billing_issue', 'product_inquiry']
        }
        
        generator = ConversationDataGenerator(config)
        conversations = generator.generate_dataset()
        summary = generator.get_conversation_summary(conversations)
        
        assert summary['total_conversations'] == 10
        assert 'topic_distribution' in summary
        assert 'total_duration_hours' in summary
        assert summary['total_duration_hours'] > 0


if __name__ == "__main__":
    pytest.main([__file__])
