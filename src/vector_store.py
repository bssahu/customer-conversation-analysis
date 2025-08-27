"""
Vector Store Operations for Customer Conversations
Handles Qdrant vector database operations and text embeddings
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, 
    CreateCollection, CollectionInfo, Filter, FieldCondition, MatchValue
)
from sentence_transformers import SentenceTransformer
import json
from datetime import datetime
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConversationVectorStore:
    """Manages vector operations for customer conversations using Qdrant"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.qdrant_config = config.get('vector_store', {}).get('qdrant', {})
        
        # Initialize Qdrant client
        self.client = QdrantClient(
            host=self.qdrant_config.get('host', 'localhost'),
            port=self.qdrant_config.get('port', 6333)
        )
        
        # Initialize sentence transformer for embeddings
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_size = self.embedding_model.get_sentence_embedding_dimension()
        
        # Collection configuration
        self.collection_name = self.qdrant_config.get('collection_name', 'customer_conversations')
        self.batch_size = self.qdrant_config.get('batch_size', 100)
        
        # Initialize collection
        self._ensure_collection_exists()
        
        logger.info(f"Initialized vector store with collection: {self.collection_name}")

    def _ensure_collection_exists(self):
        """Ensure the Qdrant collection exists with proper configuration"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")
                
                # Create collection with proper vector configuration
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                
                # Create payload indexes for efficient filtering
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="topic",
                    field_schema="keyword"
                )
                
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="category",
                    field_schema="keyword"
                )
                
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="priority",
                    field_schema="keyword"
                )
                
                logger.info(f"Successfully created collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
                
        except Exception as e:
            logger.error(f"Error ensuring collection exists: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        try:
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def prepare_conversation_text(self, conversation: Dict[str, Any]) -> str:
        """Prepare conversation text for embedding by combining relevant information"""
        # Combine topic, category, and message content
        topic = conversation.get('topic', '')
        category = conversation.get('category', '')
        
        # Combine all message content
        messages = conversation.get('messages', [])
        message_texts = []
        for msg in messages:
            if msg.get('sender') == 'customer':  # Focus on customer messages
                message_texts.append(msg.get('content', ''))
        
        # Create a comprehensive text representation
        combined_text = f"Topic: {topic} Category: {category} "
        combined_text += " ".join(message_texts)
        
        return combined_text.strip()

    def add_conversations(self, conversations: List[Dict[str, Any]]) -> bool:
        """Add conversations to the vector store"""
        try:
            logger.info(f"Adding {len(conversations)} conversations to vector store...")
            
            # Prepare texts and metadata
            texts = []
            metadata_list = []
            
            for conv in conversations:
                text = self.prepare_conversation_text(conv)
                texts.append(text)
                
                # Prepare metadata payload
                metadata = {
                    'conversation_id': conv.get('id'),
                    'topic': conv.get('topic'),
                    'category': conv.get('category'),
                    'priority': conv.get('priority'),
                    'status': conv.get('status'),
                    'total_duration_minutes': conv.get('total_duration_minutes'),
                    'satisfaction_score': conv.get('satisfaction_score'),
                    'customer_id': conv.get('customer_id'),
                    'agent_id': conv.get('agent_id'),
                    'start_time': conv.get('start_time'),
                    'end_time': conv.get('end_time'),
                    'message_count': len(conv.get('messages', [])),
                    'original_text': text
                }
                metadata_list.append(metadata)
            
            # Generate embeddings in batches
            all_embeddings = []
            all_points = []
            
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_metadata = metadata_list[i:i + self.batch_size]
                
                # Generate embeddings for batch
                batch_embeddings = self.generate_embeddings(batch_texts)
                all_embeddings.extend(batch_embeddings)
                
                # Create points for batch
                for j, (embedding, metadata) in enumerate(zip(batch_embeddings, batch_metadata)):
                    point = PointStruct(
                        id=i + j,
                        vector=embedding.tolist(),
                        payload=metadata
                    )
                    all_points.append(point)
                
                logger.info(f"Processed batch {i//self.batch_size + 1}/{(len(texts) + self.batch_size - 1)//self.batch_size}")
            
            # Upload all points to Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=all_points
            )
            
            logger.info(f"Successfully added {len(conversations)} conversations to vector store")
            return True
            
        except Exception as e:
            logger.error(f"Error adding conversations to vector store: {e}")
            return False

    def search_similar_conversations(
        self, 
        query_text: str, 
        limit: int = 10,
        score_threshold: float = 0.7,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar conversations based on text similarity"""
        try:
            # Generate embedding for query text
            query_embedding = self.generate_embeddings([query_text])[0]
            
            # Prepare search parameters
            search_params = {
                'collection_name': self.collection_name,
                'query_vector': query_embedding.tolist(),
                'limit': limit,
                'score_threshold': score_threshold
            }
            
            # Add filters if provided
            if filters:
                search_params['query_filter'] = self._build_filter(filters)
            
            # Perform search
            search_results = self.client.search(**search_params)
            
            # Format results
            results = []
            for result in search_results:
                results.append({
                    'conversation_id': result.payload.get('conversation_id'),
                    'score': result.score,
                    'topic': result.payload.get('topic'),
                    'category': result.payload.get('category'),
                    'priority': result.payload.get('priority'),
                    'total_duration_minutes': result.payload.get('total_duration_minutes'),
                    'satisfaction_score': result.payload.get('satisfaction_score'),
                    'payload': result.payload
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching similar conversations: {e}")
            return []

    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """Build Qdrant filter from dictionary"""
        conditions = []
        
        for field, value in filters.items():
            if isinstance(value, list):
                # Handle multiple values (OR condition)
                or_conditions = []
                for v in value:
                    or_conditions.append(FieldCondition(key=field, match=MatchValue(value=v)))
                conditions.append(Filter(should=or_conditions))
            else:
                # Single value
                conditions.append(FieldCondition(key=field, match=MatchValue(value=value)))
        
        return Filter(must=conditions)

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'name': info.name,
                'vector_size': info.config.params.vectors.size,
                'distance': str(info.config.params.vectors.distance),
                'points_count': info.points_count,
                'segments_count': info.segments_count,
                'status': str(info.status)
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}

    def get_conversation_by_id(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific conversation by ID"""
        try:
            # Search for conversation with specific ID
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id))]
                ),
                limit=1
            )
            
            if results[0]:
                return results[0][0].payload
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving conversation {conversation_id}: {e}")
            return None

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation from the vector store"""
        try:
            # Find the point ID for the conversation
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id))]
                ),
                limit=1
            )
            
            if results[0]:
                point_id = results[0][0].id
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=[point_id]
                )
                logger.info(f"Deleted conversation {conversation_id}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error deleting conversation {conversation_id}: {e}")
            return False

    def clear_collection(self) -> bool:
        """Clear all conversations from the collection"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=[]  # Empty selector deletes all points
            )
            logger.info(f"Cleared collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            return False

    def export_embeddings(self, filepath: str) -> bool:
        """Export all embeddings and metadata to a file"""
        try:
            # Get all points from collection
            all_points = []
            offset = 0
            limit = 1000
            
            while True:
                results = self.client.scroll(
                    collection_name=self.collection_name,
                    offset=offset,
                    limit=limit
                )
                
                if not results[0]:
                    break
                
                all_points.extend(results[0])
                offset += limit
                
                if len(results[0]) < limit:
                    break
            
            # Prepare export data
            export_data = {
                'collection_name': self.collection_name,
                'vector_size': self.vector_size,
                'total_points': len(all_points),
                'export_timestamp': datetime.now().isoformat(),
                'points': []
            }
            
            for point in all_points:
                export_data['points'].append({
                    'id': point.id,
                    'vector': point.vector,
                    'payload': point.payload
                })
            
            # Save to file
            with open(filepath, 'wb') as f:
                pickle.dump(export_data, f)
            
            logger.info(f"Exported {len(all_points)} points to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting embeddings: {e}")
            return False

if __name__ == "__main__":
    # Example usage
    config = {
        'vector_store': {
            'qdrant': {
                'host': 'localhost',
                'port': 6333,
                'collection_name': 'test_conversations',
                'batch_size': 50
            }
        }
    }
    
    vector_store = ConversationVectorStore(config)
    
    # Test collection info
    info = vector_store.get_collection_info()
    print("Collection Info:", json.dumps(info, indent=2))
