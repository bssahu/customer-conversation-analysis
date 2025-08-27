"""
LLM Analyzer for Customer Conversations
Integrates with Anthropic Claude via AWS Bedrock for semantic analysis
"""

import logging
import json
import os
from typing import List, Dict, Any, Optional, Tuple
import boto3
from anthropic import Anthropic
import time
from datetime import datetime
import hashlib
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConversationLLMAnalyzer:
    """LLM-based analysis of customer conversations using Anthropic Claude"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm_config = config.get('llm', {})
        
        # Initialize LLM provider
        self.provider = self.llm_config.get('provider', 'anthropic_bedrock')
        self.model = self.llm_config.get('model', 'anthropic.claude-3-sonnet-20240229-v1:0')
        self.max_tokens = self.llm_config.get('max_tokens', 1000)
        self.temperature = self.llm_config.get('temperature', 0.1)
        self.max_conversations_per_batch = self.llm_config.get('max_conversations_per_batch', 100)
        self.use_caching = self.llm_config.get('use_caching', True)
        
        # Initialize clients
        if self.provider == 'anthropic_bedrock':
            self._init_bedrock_client()
        elif self.provider == 'anthropic_direct':
            self._init_anthropic_client()
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        
        # Caching
        self.cache_dir = "cache/llm_analysis"
        if self.use_caching:
            os.makedirs(self.cache_dir, exist_ok=True)
        
        # Analysis templates
        self.analysis_templates = {
            'topic_classification': self._get_topic_classification_prompt(),
            'sentiment_analysis': self._get_sentiment_analysis_prompt(),
            'intent_extraction': self._get_intent_extraction_prompt(),
            'summary_generation': self._get_summary_generation_prompt(),
            'cluster_labeling': self._get_cluster_labeling_prompt()
        }
        
        logger.info(f"Initialized LLM Analyzer with provider: {self.provider}, model: {self.model}")

    def _init_bedrock_client(self):
        """Initialize AWS Bedrock client"""
        try:
            self.bedrock_client = boto3.client(
                service_name='bedrock-runtime',
                region_name=os.getenv('AWS_DEFAULT_REGION', 'us-east-1')
            )
            logger.info("Initialized AWS Bedrock client")
        except Exception as e:
            logger.error(f"Error initializing Bedrock client: {e}")
            raise

    def _init_anthropic_client(self):
        """Initialize direct Anthropic client"""
        try:
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
            
            self.anthropic_client = Anthropic(api_key=api_key)
            logger.info("Initialized direct Anthropic client")
        except Exception as e:
            logger.error(f"Error initializing Anthropic client: {e}")
            raise

    def _get_topic_classification_prompt(self) -> str:
        """Get prompt template for topic classification"""
        return """You are an expert at analyzing customer service conversations. 
        
Given a conversation, classify it into one of these categories:
- product_inquiry: Questions about product features, pricing, availability
- technical_support: Technical issues, bugs, system problems
- billing_issue: Payment problems, refunds, subscription issues
- feature_request: Requests for new features or improvements
- complaint: Customer complaints about service or product quality
- general_question: General questions not fitting other categories
- account_management: Account access, settings, profile changes
- order_status: Order tracking, delivery questions
- refund_request: Specific refund requests
- partnership_inquiry: Business partnership questions

Conversation: {conversation_text}

Provide your response in this exact JSON format:
{{
    "topic": "category_name",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why this category was chosen"
}}"""

    def _get_sentiment_analysis_prompt(self) -> str:
        """Get prompt template for sentiment analysis"""
        return """You are an expert at analyzing customer sentiment in conversations.

Analyze the sentiment of this customer conversation and provide:
- Overall sentiment (positive, negative, neutral, mixed)
- Sentiment score (1-10, where 1 is very negative, 10 is very positive)
- Key emotional indicators
- Customer satisfaction level

Conversation: {conversation_text}

Provide your response in this exact JSON format:
{{
    "sentiment": "sentiment_type",
    "sentiment_score": 7,
    "emotional_indicators": ["frustrated", "hopeful"],
    "satisfaction_level": "moderate",
    "reasoning": "Brief explanation of the sentiment analysis"
}}"""

    def _get_intent_extraction_prompt(self) -> str:
        """Get prompt template for intent extraction"""
        return """You are an expert at understanding customer intent from conversations.

Extract the primary and secondary intents from this customer conversation:
- Primary intent: The main reason the customer contacted support
- Secondary intents: Additional goals or needs expressed
- Urgency level: How urgent this request is
- Expected outcome: What the customer hopes to achieve

Conversation: {conversation_text}

Provide your response in this exact JSON format:
{{
    "primary_intent": "main_reason",
    "secondary_intents": ["additional_goal1", "additional_goal2"],
    "urgency_level": "high/medium/low",
    "expected_outcome": "what_customer_wants",
    "confidence": 0.9
}}"""

    def _get_summary_generation_prompt(self) -> str:
        """Get prompt template for summary generation"""
        return """You are an expert at summarizing customer service conversations.

Create a concise summary of this conversation that includes:
- Main issue or request
- Key points discussed
- Resolution or outcome
- Customer sentiment
- Agent performance notes

Conversation: {conversation_text}

Provide your response in this exact JSON format:
{{
    "summary": "Brief summary of the conversation",
    "main_issue": "Primary problem or request",
    "key_points": ["point1", "point2", "point3"],
    "resolution": "How the issue was resolved",
    "customer_sentiment": "Overall customer mood",
    "agent_notes": "Observations about agent performance"
}}"""

    def _get_cluster_labeling_prompt(self) -> str:
        """Get prompt template for cluster labeling"""
        return """You are an expert at analyzing groups of similar customer conversations.

Given a cluster of conversations with similar characteristics, provide:
- Descriptive label for the cluster
- Common themes across conversations
- Representative examples
- Business insights

Cluster Information:
{cluster_info}

Provide your response in this exact JSON format:
{{
    "cluster_label": "Descriptive name for this cluster",
    "common_themes": ["theme1", "theme2", "theme3"],
    "representative_examples": ["example1", "example2"],
    "business_insights": "What this cluster tells us about customer needs",
    "priority_level": "high/medium/low",
    "recommended_actions": ["action1", "action2"]
}}"""

    def _get_cache_key(self, content: str, analysis_type: str) -> str:
        """Generate cache key for content and analysis type"""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{analysis_type}_{content_hash}.pkl"

    def _get_from_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve analysis result from cache"""
        if not self.use_caching:
            return None
        
        cache_file = os.path.join(self.cache_dir, cache_key)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_result = pickle.load(f)
                logger.info(f"Retrieved {cache_key} from cache")
                return cached_result
            except Exception as e:
                logger.warning(f"Error reading cache file {cache_key}: {e}")
        
        return None

    def _save_to_cache(self, cache_key: str, result: Dict[str, Any]):
        """Save analysis result to cache"""
        if not self.use_caching:
            return
        
        try:
            cache_file = os.path.join(self.cache_dir, cache_key)
            with open(cache_file, 'wb') as f:
                pickle.dump(result, f)
            logger.info(f"Saved {cache_key} to cache")
        except Exception as e:
            logger.warning(f"Error saving to cache {cache_key}: {e}")

    def _call_bedrock(self, prompt: str) -> Dict[str, Any]:
        """Make API call to AWS Bedrock"""
        try:
            # Prepare the request
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            }
            
            # Make the API call
            response = self.bedrock_client.invoke_model(
                modelId=self.model,
                body=json.dumps(request_body)
            )
            
            # Parse response
            response_body = json.loads(response.get('body').read())
            content = response_body.get('content', [])
            
            if content and len(content) > 0:
                text_response = content[0].get('text', '')
                try:
                    # Try to parse JSON response
                    return json.loads(text_response)
                except json.JSONDecodeError:
                    # Return raw text if JSON parsing fails
                    return {"raw_response": text_response, "error": "Failed to parse JSON"}
            else:
                return {"error": "Empty response from Bedrock"}
                
        except Exception as e:
            logger.error(f"Error calling Bedrock API: {e}")
            return {"error": str(e)}

    def _call_anthropic_direct(self, prompt: str) -> Dict[str, Any]:
        """Make direct API call to Anthropic"""
        try:
            response = self.anthropic_client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            text_response = response.content[0].text
            
            try:
                # Try to parse JSON response
                return json.loads(text_response)
            except json.JSONDecodeError:
                # Return raw text if JSON parsing fails
                return {"raw_response": text_response, "error": "Failed to parse JSON"}
                
        except Exception as e:
            logger.error(f"Error calling Anthropic API: {e}")
            return {"error": str(e)}

    def analyze_conversation(self, conversation_text: str, analysis_type: str = 'topic_classification') -> Dict[str, Any]:
        """Analyze a single conversation using LLM"""
        try:
            # Check cache first
            cache_key = self._get_cache_key(conversation_text, analysis_type)
            cached_result = self._get_from_cache(cache_key)
            if cached_result:
                return cached_result
            
            # Get appropriate prompt template
            if analysis_type not in self.analysis_templates:
                raise ValueError(f"Unsupported analysis type: {analysis_type}")
            
            prompt_template = self.analysis_templates[analysis_type]
            prompt = prompt_template.format(conversation_text=conversation_text)
            
            # Make API call
            if self.provider == 'anthropic_bedrock':
                result = self._call_bedrock(prompt)
            else:
                result = self._call_anthropic_direct(prompt)
            
            # Save to cache
            if result and 'error' not in result:
                self._save_to_cache(cache_key, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing conversation: {e}")
            return {"error": str(e)}

    def analyze_conversation_batch(
        self, 
        conversations: List[Dict[str, Any]], 
        analysis_type: str = 'topic_classification'
    ) -> List[Dict[str, Any]]:
        """Analyze multiple conversations in batches to minimize API calls"""
        try:
            logger.info(f"Analyzing {len(conversations)} conversations in batches...")
            
            results = []
            
            # Process in batches
            for i in range(0, len(conversations), self.max_conversations_per_batch):
                batch = conversations[i:i + self.max_conversations_per_batch]
                logger.info(f"Processing batch {i//self.max_conversations_per_batch + 1}/{(len(conversations) + self.max_conversations_per_batch - 1)//self.max_conversations_per_batch}")
                
                batch_results = []
                for conv in batch:
                    # Prepare conversation text
                    conv_text = self._prepare_conversation_for_analysis(conv)
                    
                    # Analyze conversation
                    analysis_result = self.analyze_conversation(conv_text, analysis_type)
                    
                    # Combine conversation data with analysis
                    combined_result = {
                        'conversation_id': conv.get('id'),
                        'analysis_type': analysis_type,
                        'analysis_result': analysis_result,
                        'conversation_metadata': {
                            'topic': conv.get('topic'),
                            'category': conv.get('category'),
                            'duration': conv.get('total_duration_minutes'),
                            'satisfaction': conv.get('satisfaction_score')
                        }
                    }
                    
                    batch_results.append(combined_result)
                
                results.extend(batch_results)
                
                # Rate limiting - add delay between batches
                if i + self.max_conversations_per_batch < len(conversations):
                    time.sleep(1)  # 1 second delay between batches
            
            logger.info(f"Completed analysis of {len(conversations)} conversations")
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing conversation batch: {e}")
            return []

    def _prepare_conversation_for_analysis(self, conversation: Dict[str, Any]) -> str:
        """Prepare conversation data for LLM analysis"""
        # Extract key information
        topic = conversation.get('topic', '')
        category = conversation.get('category', '')
        messages = conversation.get('messages', [])
        
        # Combine customer messages (focus on customer intent)
        customer_messages = []
        for msg in messages:
            if msg.get('sender') == 'customer':
                customer_messages.append(msg.get('content', ''))
        
        # Create analysis text
        analysis_text = f"Topic: {topic}\nCategory: {category}\n\nCustomer Messages:\n"
        for i, msg in enumerate(customer_messages, 1):
            analysis_text += f"{i}. {msg}\n"
        
        return analysis_text.strip()

    def analyze_cluster(self, cluster_info: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a cluster of conversations using LLM"""
        try:
            # Prepare cluster information for analysis
            cluster_text = json.dumps(cluster_info, indent=2)
            
            # Analyze using cluster labeling prompt
            result = self.analyze_conversation(cluster_text, 'cluster_labeling')
            
            return {
                'cluster_id': cluster_info.get('cluster_id'),
                'cluster_analysis': result,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error analyzing cluster: {e}")
            return {"error": str(e)}

    def generate_conversation_summary(self, conversation: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive summary of a conversation"""
        try:
            conv_text = self._prepare_conversation_for_analysis(conversation)
            summary_result = self.analyze_conversation(conv_text, 'summary_generation')
            
            return {
                'conversation_id': conversation.get('id'),
                'summary': summary_result,
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error generating conversation summary: {e}")
            return {"error": str(e)}

    def get_analysis_statistics(self) -> Dict[str, Any]:
        """Get statistics about LLM analysis usage"""
        try:
            cache_files = os.listdir(self.cache_dir) if os.path.exists(self.cache_dir) else []
            
            # Count analysis types
            analysis_counts = {}
            for filename in cache_files:
                if filename.endswith('.pkl'):
                    analysis_type = filename.split('_')[0]
                    analysis_counts[analysis_type] = analysis_counts.get(analysis_type, 0) + 1
            
            return {
                'total_cached_analyses': len(cache_files),
                'analysis_type_distribution': analysis_counts,
                'cache_directory': self.cache_dir,
                'provider': self.provider,
                'model': self.model
            }
            
        except Exception as e:
            logger.error(f"Error getting analysis statistics: {e}")
            return {"error": str(e)}

if __name__ == "__main__":
    # Example usage
    config = {
        'llm': {
            'provider': 'anthropic_bedrock',
            'model': 'anthropic.claude-3-sonnet-20240229-v1:0',
            'max_tokens': 1000,
            'temperature': 0.1,
            'max_conversations_per_batch': 50,
            'use_caching': True
        }
    }
    
    analyzer = ConversationLLMAnalyzer(config)
    print("ConversationLLMAnalyzer initialized successfully")

