"""
Data Generator for Customer Conversations
Generates realistic random conversation data for analysis
"""

import random
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any
import json
import os
from dataclasses import dataclass, asdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Message:
    """Represents a single message in a conversation"""
    id: str
    timestamp: datetime
    sender: str  # "customer" or "agent"
    content: str
    message_type: str  # "text", "image", "file"

@dataclass
class Conversation:
    """Represents a complete customer conversation"""
    id: str
    customer_id: str
    agent_id: str
    start_time: datetime
    end_time: datetime
    topic: str
    category: str
    priority: str
    status: str
    messages: List[Message]
    total_duration_minutes: float
    satisfaction_score: float

class ConversationDataGenerator:
    """Generates realistic customer conversation data"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.topics = config.get('conversation_topics', [])
        self.num_conversations = config.get('num_conversations', 20000)
        
        # Conversation templates for realistic data
        self.conversation_templates = {
            "product_inquiry": [
                "I'm interested in your product. Can you tell me more about the features?",
                "What's the pricing for your premium plan?",
                "Do you offer a free trial?",
                "How does this compare to your competitors?",
                "Can you send me a demo?"
            ],
            "technical_support": [
                "I'm having trouble logging into my account",
                "The app keeps crashing when I try to upload files",
                "I can't access the dashboard",
                "There's an error message that won't go away",
                "The sync feature isn't working properly"
            ],
            "billing_issue": [
                "I was charged twice for the same service",
                "I want to cancel my subscription",
                "I need a refund for last month's charge",
                "Can you explain these charges on my bill?",
                "I want to change my payment method"
            ],
            "feature_request": [
                "It would be great if you could add dark mode",
                "Can you implement two-factor authentication?",
                "I need an export feature for my data",
                "Would you consider adding mobile app support?",
                "Can you add integration with other tools?"
            ],
            "complaint": [
                "The service has been very slow lately",
                "I'm not satisfied with the customer support",
                "The product quality has declined",
                "I've been waiting for a response for days",
                "This is not what I expected when I signed up"
            ]
        }
        
        # Agent responses
        self.agent_responses = [
            "Thank you for reaching out. Let me help you with that.",
            "I understand your concern. Let me look into this for you.",
            "I apologize for the inconvenience. Let me resolve this issue.",
            "That's a great question. Here's what I can tell you...",
            "I can definitely help you with that. Let me check your account.",
            "Thank you for your feedback. We're always working to improve.",
            "I see the issue. Let me fix this right away.",
            "Let me transfer you to a specialist who can better assist you.",
            "I've made the necessary changes to your account.",
            "Is there anything else I can help you with today?"
        ]
        
        # Customer names for variety
        self.customer_names = [
            "John Smith", "Sarah Johnson", "Michael Brown", "Emily Davis", "David Wilson",
            "Lisa Anderson", "James Taylor", "Jennifer Martinez", "Robert Garcia", "Amanda Rodriguez",
            "William Lee", "Jessica White", "Christopher Hall", "Ashley Allen", "Daniel Young",
            "Nicole King", "Matthew Wright", "Stephanie Green", "Andrew Baker", "Rachel Adams"
        ]
        
        # Agent names
        self.agent_names = [
            "Alex Chen", "Maria Garcia", "David Kim", "Sarah Johnson", "Michael Rodriguez",
            "Lisa Thompson", "James Wilson", "Jennifer Brown", "Robert Davis", "Amanda Miller"
        ]

    def generate_message_content(self, topic: str, sender: str) -> str:
        """Generate realistic message content based on topic and sender"""
        if sender == "customer":
            if topic in self.conversation_templates:
                return random.choice(self.conversation_templates[topic])
            else:
                # Generic customer messages
                generic_messages = [
                    "I need help with something",
                    "Can you assist me?",
                    "I have a question",
                    "I'm experiencing an issue",
                    "I'd like to know more about..."
                ]
                return random.choice(generic_messages)
        else:
            # Agent responses
            return random.choice(self.agent_responses)

    def generate_conversation(self) -> Conversation:
        """Generate a single conversation with realistic data"""
        # Generate conversation metadata
        conversation_id = str(uuid.uuid4())
        customer_id = f"CUST_{random.randint(10000, 99999)}"
        agent_id = f"AGENT_{random.randint(1000, 9999)}"
        
        # Random time within last 30 days
        end_time = datetime.now() - timedelta(days=random.randint(0, 30))
        start_time = end_time - timedelta(minutes=random.randint(5, 120))
        
        # Random topic and category
        topic = random.choice(self.topics)
        category = topic.replace("_", " ").title()
        
        # Priority and status
        priority = random.choice(["low", "medium", "high", "urgent"])
        status = random.choice(["resolved", "in_progress", "pending", "escalated"])
        
        # Generate messages
        num_messages = random.randint(
            self.config.get('min_messages_per_conversation', 3),
            self.config.get('max_messages_per_conversation', 15)
        )
        
        messages = []
        current_time = start_time
        
        for i in range(num_messages):
            # Alternate between customer and agent
            sender = "customer" if i % 2 == 0 else "agent"
            
            # Add some randomness to message timing
            if i > 0:
                time_gap = random.randint(1, 10)
                current_time += timedelta(minutes=time_gap)
            
            message = Message(
                id=str(uuid.uuid4()),
                timestamp=current_time,
                sender=sender,
                content=self.generate_message_content(topic, sender),
                message_type="text"
            )
            messages.append(message)
        
        # Calculate duration
        duration = (end_time - start_time).total_seconds() / 60
        
        # Satisfaction score (1-5)
        satisfaction_score = round(random.uniform(1.0, 5.0), 1)
        
        return Conversation(
            id=conversation_id,
            customer_id=customer_id,
            agent_id=agent_id,
            start_time=start_time,
            end_time=end_time,
            topic=topic,
            category=category,
            priority=priority,
            status=status,
            messages=messages,
            total_duration_minutes=duration,
            satisfaction_score=satisfaction_score
        )

    def generate_dataset(self) -> List[Conversation]:
        """Generate the complete dataset of conversations"""
        logger.info(f"Generating {self.num_conversations} conversations...")
        
        conversations = []
        for i in range(self.num_conversations):
            if i % 1000 == 0:
                logger.info(f"Generated {i} conversations...")
            
            conversation = self.generate_conversation()
            conversations.append(conversation)
        
        logger.info(f"Successfully generated {len(conversations)} conversations")
        return conversations

    def save_to_json(self, conversations: List[Conversation], filename: str = "conversations.json"):
        """Save conversations to JSON file"""
        # Convert dataclasses to dictionaries
        conversations_dict = []
        for conv in conversations:
            conv_dict = asdict(conv)
            # Convert datetime objects to strings
            conv_dict['start_time'] = conv.start_time.isoformat()
            conv_dict['end_time'] = conv.end_time.isoformat()
            for msg in conv_dict['messages']:
                msg['timestamp'] = msg['timestamp'].isoformat()
            conversations_dict.append(conv_dict)
        
        filepath = os.path.join("data", filename)
        os.makedirs("data", exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(conversations_dict, f, indent=2)
        
        logger.info(f"Saved {len(conversations)} conversations to {filepath}")

    def save_to_csv(self, conversations: List[Conversation], filename: str = "conversations.csv"):
        """Save conversations to CSV file"""
        import pandas as pd
        
        # Flatten conversations for CSV format
        csv_data = []
        for conv in conversations:
            for msg in conv.messages:
                csv_data.append({
                    'conversation_id': conv.id,
                    'customer_id': conv.customer_id,
                    'agent_id': conv.agent_id,
                    'start_time': conv.start_time,
                    'end_time': conv.end_time,
                    'topic': conv.topic,
                    'category': conv.category,
                    'priority': conv.priority,
                    'status': conv.status,
                    'message_id': msg.id,
                    'message_timestamp': msg.timestamp,
                    'sender': msg.sender,
                    'content': msg.content,
                    'message_type': msg.message_type,
                    'total_duration_minutes': conv.total_duration_minutes,
                    'satisfaction_score': conv.satisfaction_score
                })
        
        df = pd.DataFrame(csv_data)
        filepath = os.path.join("data", filename)
        os.makedirs("data", exist_ok=True)
        
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {len(csv_data)} messages to {filepath}")

    def get_conversation_summary(self, conversations: List[Conversation]) -> Dict[str, Any]:
        """Generate summary statistics for the dataset"""
        total_messages = sum(len(conv.messages) for conv in conversations)
        total_duration = sum(conv.total_duration_minutes for conv in conversations)
        avg_satisfaction = sum(conv.satisfaction_score for conv in conversations) / len(conversations)
        
        # Topic distribution
        topic_counts = {}
        for conv in conversations:
            topic_counts[conv.topic] = topic_counts.get(conv.topic, 0) + 1
        
        # Priority distribution
        priority_counts = {}
        for conv in conversations:
            priority_counts[conv.priority] = priority_counts.get(conv.priority, 0) + 1
        
        return {
            'total_conversations': len(conversations),
            'total_messages': total_messages,
            'total_duration_hours': round(total_duration / 60, 2),
            'average_duration_minutes': round(total_duration / len(conversations), 2),
            'average_satisfaction': round(avg_satisfaction, 2),
            'topic_distribution': topic_counts,
            'priority_distribution': priority_counts,
            'date_range': {
                'earliest': min(conv.start_time for conv in conversations).isoformat(),
                'latest': max(conv.end_time for conv in conversations).isoformat()
            }
        }

if __name__ == "__main__":
    # Example usage
    config = {
        'num_conversations': 100,  # Small sample for testing
        'min_messages_per_conversation': 3,
        'max_messages_per_conversation': 10,
        'conversation_topics': ['product_inquiry', 'technical_support', 'billing_issue']
    }
    
    generator = ConversationDataGenerator(config)
    conversations = generator.generate_dataset()
    
    # Save data
    generator.save_to_json(conversations, "sample_conversations.json")
    generator.save_to_csv(conversations, "sample_conversations.csv")
    
    # Print summary
    summary = generator.get_conversation_summary(conversations)
    print("Dataset Summary:")
    print(json.dumps(summary, indent=2))
