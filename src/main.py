"""
Main Application for Customer Conversation Analysis
Orchestrates the entire analysis pipeline
"""

import argparse
import logging
import yaml
import os
import sys
from typing import Dict, Any, Optional
from datetime import datetime
import json

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generator import ConversationDataGenerator
from vector_store import ConversationVectorStore
from clustering import ConversationClusterer
from llm_analyzer import ConversationLLMAnalyzer
from report_generator import ConversationReportGenerator

# Create necessary directories first
os.makedirs('logs', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('reports', exist_ok=True)
os.makedirs('cache/llm_analysis', exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/analysis.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ConversationAnalysisPipeline:
    """Main pipeline for customer conversation analysis"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        
        # Initialize components
        self.data_generator = None
        self.vector_store = None
        self.clusterer = None
        self.llm_analyzer = None
        self.report_generator = None
        
        # Create necessary directories
        self._create_directories()
        
        logger.info("Initialized ConversationAnalysisPipeline")

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise

    def _create_directories(self):
        """Create necessary directories for the application"""
        directories = ['logs', 'data', 'reports', 'cache', 'cache/llm_analysis']
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        logger.info("Created necessary directories")

    def generate_data(self, force_regenerate: bool = False) -> bool:
        """Generate conversation data if it doesn't exist or if forced"""
        try:
            data_file = "data/conversations.json"
            
            if not force_regenerate and os.path.exists(data_file):
                logger.info("Conversation data already exists, skipping generation")
                return True
            
            logger.info("Generating conversation data...")
            
            # Initialize data generator
            self.data_generator = ConversationDataGenerator(self.config)
            
            # Generate conversations
            conversations = self.data_generator.generate_dataset()
            
            # Save data
            self.data_generator.save_to_json(conversations, "conversations.json")
            self.data_generator.save_to_csv(conversations, "conversations.csv")
            
            # Generate summary
            summary = self.data_generator.get_conversation_summary(conversations)
            
            # Save summary
            with open("data/data_summary.json", 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            logger.info(f"Generated {len(conversations)} conversations successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error generating data: {e}")
            return False

    def load_data(self) -> Optional[Dict[str, Any]]:
        """Load existing conversation data"""
        try:
            data_file = "data/conversations.json"
            summary_file = "data/data_summary.json"
            
            if not os.path.exists(data_file):
                logger.error("Conversation data not found. Please generate data first.")
                return None
            
            # Load conversations
            with open(data_file, 'r') as f:
                conversations = json.load(f)
            
            # Load summary
            if os.path.exists(summary_file):
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
            else:
                # Generate summary if not exists
                self.data_generator = ConversationDataGenerator(self.config)
                summary = self.data_generator.get_conversation_summary(conversations)
            
            logger.info(f"Loaded {len(conversations)} conversations")
            return {
                'conversations': conversations,
                'summary': summary
            }
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return None

    def setup_vector_store(self) -> bool:
        """Initialize and setup vector store"""
        try:
            logger.info("Setting up vector store...")
            
            self.vector_store = ConversationVectorStore(self.config)
            
            # Test connection
            collection_info = self.vector_store.get_collection_info()
            logger.info(f"Vector store connected: {collection_info}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error setting up vector store: {e}")
            return False

    def add_conversations_to_vector_store(self, conversations: list) -> bool:
        """Add conversations to vector store"""
        try:
            if not self.vector_store:
                logger.error("Vector store not initialized")
                return False
            
            logger.info("Adding conversations to vector store...")
            
            success = self.vector_store.add_conversations(conversations)
            
            if success:
                collection_info = self.vector_store.get_collection_info()
                logger.info(f"Added conversations to vector store. Collection info: {collection_info}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error adding conversations to vector store: {e}")
            return False

    def perform_clustering(self) -> Optional[Dict[str, Any]]:
        """Perform clustering analysis on conversations"""
        try:
            if not self.vector_store:
                logger.error("Vector store not initialized")
                return None
            
            logger.info("Performing clustering analysis...")
            
            # Initialize clusterer
            self.clusterer = ConversationClusterer(self.config)
            
            # Prepare embeddings
            embeddings = self.clusterer.prepare_embeddings([], self.vector_store)
            
            # Reduce dimensionality
            reduced_embeddings = self.clusterer.reduce_dimensionality(embeddings)
            
            # Perform clustering
            cluster_labels, clustering_metrics = self.clusterer.perform_clustering(embeddings)
            
            # Store metrics
            self.clusterer.clustering_metrics = clustering_metrics
            
            # Analyze clusters
            cluster_analysis = self.clusterer.analyze_clusters(cluster_labels, self.clusterer.metadata)
            
            # Generate visualizations
            viz_files = self.clusterer.visualize_clusters("reports")
            
            # Export results
            cluster_results_file = self.clusterer.export_cluster_results(cluster_analysis, "reports")
            
            logger.info(f"Clustering completed: {clustering_metrics.get('n_clusters', 0)} clusters identified")
            return cluster_analysis
            
        except Exception as e:
            logger.error(f"Error performing clustering: {e}")
            return None

    def perform_llm_analysis(self, conversations: list, cluster_analysis: Dict[str, Any]) -> Optional[list]:
        """Perform LLM analysis on conversations and clusters"""
        try:
            logger.info("Performing LLM analysis...")
            
            # Initialize LLM analyzer
            self.llm_analyzer = ConversationLLMAnalyzer(self.config)
            
            # Analyze sample conversations (to minimize API calls)
            sample_size = min(100, len(conversations))  # Analyze only 100 conversations
            sample_conversations = conversations[:sample_size]
            
            logger.info(f"Analyzing {len(sample_conversations)} sample conversations with LLM...")
            
            # Perform topic classification
            topic_analysis = self.llm_analyzer.analyze_conversation_batch(
                sample_conversations, 'topic_classification'
            )
            
            # Analyze clusters
            cluster_llm_analysis = []
            if 'cluster_statistics' in cluster_analysis:
                for cluster_id, stats in list(cluster_analysis['cluster_statistics'].items())[:5]:  # Analyze top 5 clusters
                    cluster_info = {
                        'cluster_id': cluster_id,
                        'size': stats['size'],
                        'topics': stats['topics'],
                        'avg_duration': stats['avg_duration'],
                        'avg_satisfaction': stats['avg_satisfaction']
                    }
                    
                    analysis = self.llm_analyzer.analyze_cluster(cluster_info)
                    cluster_llm_analysis.append(analysis)
            
            # Combine results
            llm_results = {
                'conversation_analysis': topic_analysis,
                'cluster_analysis': cluster_llm_analysis,
                'analysis_statistics': self.llm_analyzer.get_analysis_statistics()
            }
            
            # Save LLM analysis results
            with open("reports/llm_analysis_results.json", 'w') as f:
                json.dump(llm_results, f, indent=2, default=str)
            
            logger.info("LLM analysis completed successfully")
            return topic_analysis
            
        except Exception as e:
            logger.error(f"Error performing LLM analysis: {e}")
            return None

    def generate_reports(self, data_summary: Dict[str, Any], cluster_analysis: Dict[str, Any], llm_analysis: list = None) -> Dict[str, str]:
        """Generate comprehensive reports"""
        try:
            logger.info("Generating comprehensive reports...")
            
            # Initialize report generator
            self.report_generator = ConversationReportGenerator(self.config)
            
            # Generate reports
            report_files = self.report_generator.generate_comprehensive_report(
                data_summary, cluster_analysis, llm_analysis, "reports"
            )
            
            logger.info(f"Generated {len(report_files)} report files")
            return report_files
            
        except Exception as e:
            logger.error(f"Error generating reports: {e}")
            return {}

    def run_full_pipeline(self, force_regenerate_data: bool = False) -> bool:
        """Run the complete analysis pipeline"""
        try:
            logger.info("Starting full conversation analysis pipeline...")
            
            # Step 1: Generate or load data
            if not self.generate_data(force_regenerate_data):
                return False
            
            # Step 2: Load data
            data = self.load_data()
            if not data:
                return False
            
            conversations = data['conversations']
            data_summary = data['summary']
            
            # Step 3: Setup vector store
            if not self.setup_vector_store():
                return False
            
            # Step 4: Add conversations to vector store
            if not self.add_conversations_to_vector_store(conversations):
                return False
            
            # Step 5: Perform clustering
            cluster_analysis = self.perform_clustering()
            if not cluster_analysis:
                return False
            
            # Step 6: Perform LLM analysis (optional, can be expensive)
            llm_analysis = None
            if self.config.get('llm', {}).get('enabled', False):
                llm_analysis = self.perform_llm_analysis(conversations, cluster_analysis)
            
            # Step 7: Generate reports
            report_files = self.generate_reports(data_summary, cluster_analysis, llm_analysis)
            
            # Step 8: Display results
            self._display_results(data_summary, cluster_analysis, report_files)
            
            logger.info("Pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return False

    def _display_results(self, data_summary: Dict[str, Any], cluster_analysis: Dict[str, Any], report_files: Dict[str, str]):
        """Display key results to the user"""
        try:
            print("\n" + "="*80)
            print("CUSTOMER CONVERSATION ANALYSIS RESULTS")
            print("="*80)
            
            # Data summary
            print(f"\n📊 DATA SUMMARY:")
            print(f"   Total Conversations: {data_summary.get('total_conversations', 'N/A'):,}")
            print(f"   Total Messages: {data_summary.get('total_messages', 'N/A'):,}")
            print(f"   Total Duration: {data_summary.get('total_duration_hours', 'N/A'):.1f} hours")
            print(f"   Average Satisfaction: {data_summary.get('average_satisfaction', 'N/A'):.2f}/5.0")
            
            # Top topics
            if 'topic_distribution' in data_summary:
                print(f"\n🏷️  TOP CONVERSATION TOPICS:")
                top_topics = sorted(data_summary['topic_distribution'].items(), key=lambda x: x[1], reverse=True)[:5]
                for i, (topic, count) in enumerate(top_topics, 1):
                    percentage = (count / data_summary['total_conversations']) * 100
                    print(f"   {i}. {topic.replace('_', ' ').title()}: {count:,} ({percentage:.1f}%)")
            
            # Cluster analysis
            if 'overall_statistics' in cluster_analysis:
                cluster_stats = cluster_analysis['overall_statistics']
                print(f"\n🔍 CLUSTERING RESULTS:")
                print(f"   Total Clusters: {cluster_stats.get('total_clusters', 'N/A')}")
                print(f"   Average Cluster Size: {cluster_stats.get('avg_cluster_size', 'N/A'):.1f}")
                print(f"   Noise Points: {cluster_stats.get('noise_points', 'N/A')}")
            
            # Report files
            print(f"\n📋 GENERATED REPORTS:")
            for report_type, filepath in report_files.items():
                if os.path.exists(filepath):
                    filename = os.path.basename(filepath)
                    print(f"   {report_type}: {filename}")
            
            # Open HTML report if available
            if 'html_report' in report_files and os.path.exists(report_files['html_report']):
                print(f"\n🌐 HTML Report: {os.path.abspath(report_files['html_report'])}")
                print("   You can open this file in your web browser to view the full report.")
            
            print("\n" + "="*80)
            
        except Exception as e:
            logger.error(f"Error displaying results: {e}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Customer Conversation Analysis Pipeline')
    parser.add_argument('--config', default='config/config.yaml', help='Path to configuration file')
    parser.add_argument('--generate-data', action='store_true', help='Generate new conversation data')
    parser.add_argument('--force-regenerate', action='store_true', help='Force regeneration of existing data')
    parser.add_argument('--analyze', action='store_true', help='Perform clustering analysis')
    parser.add_argument('--llm-analysis', action='store_true', help='Perform LLM analysis (can be expensive)')
    parser.add_argument('--generate-report', action='store_true', help='Generate comprehensive reports')
    parser.add_argument('--full-pipeline', action='store_true', help='Run the complete pipeline')
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = ConversationAnalysisPipeline(args.config)
        
        if args.full_pipeline:
            # Run complete pipeline
            success = pipeline.run_full_pipeline(args.force_regenerate)
            if not success:
                sys.exit(1)
        else:
            # Run individual steps
            if args.generate_data:
                pipeline.generate_data(args.force_regenerate)
            
            if args.analyze:
                data = pipeline.load_data()
                if data:
                    pipeline.setup_vector_store()
                    pipeline.add_conversations_to_vector_store(data['conversations'])
                    cluster_analysis = pipeline.perform_clustering()
                    if cluster_analysis:
                        print("Clustering analysis completed successfully!")
            
            if args.generate_report:
                data = pipeline.load_data()
                if data:
                    cluster_analysis = pipeline.perform_clustering()
                    if cluster_analysis:
                        report_files = pipeline.generate_reports(data['summary'], cluster_analysis)
                        print(f"Generated {len(report_files)} report files")
        
        print("\n✅ Analysis completed successfully!")
        
    except KeyboardInterrupt:
        print("\n❌ Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Analysis failed: {e}")
        logger.error(f"Application failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

