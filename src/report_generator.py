"""
Report Generator for Customer Conversations
Generates comprehensive reports with visualizations and insights
"""

import logging
import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import jinja2
import webbrowser

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConversationReportGenerator:
    """Generates comprehensive reports for customer conversation analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.reporting_config = config.get('reporting', {})
        
        # Output settings
        self.output_formats = self.reporting_config.get('output_format', ['html', 'csv', 'json'])
        self.include_visualizations = self.reporting_config.get('include_visualizations', True)
        self.include_wordclouds = self.reporting_config.get('include_wordclouds', True)
        self.include_time_analysis = self.reporting_config.get('include_time_analysis', True)
        self.include_similarity_matrix = self.reporting_config.get('include_similarity_matrix', True)
        
        # Set style for matplotlib
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Initialize Jinja2 template engine
        self.template_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader('templates'),
            autoescape=True
        )
        
        logger.info("Initialized ConversationReportGenerator")

    def generate_comprehensive_report(
        self, 
        data_summary: Dict[str, Any],
        cluster_analysis: Dict[str, Any],
        llm_analysis: Optional[List[Dict[str, Any]]] = None,
        output_dir: str = "reports"
    ) -> Dict[str, str]:
        """Generate a comprehensive report with all analysis results"""
        try:
            logger.info("Generating comprehensive report...")
            
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            report_files = {}
            
            # Generate visualizations
            if self.include_visualizations:
                viz_files = self._generate_visualizations(data_summary, cluster_analysis, output_dir)
                report_files.update(viz_files)
            
            # Generate word clouds
            if self.include_wordclouds and llm_analysis:
                wordcloud_files = self._generate_wordclouds(llm_analysis, output_dir)
                report_files.update(wordcloud_files)
            
            # Generate time analysis
            if self.include_time_analysis:
                time_files = self._generate_time_analysis(data_summary, cluster_analysis, output_dir)
                report_files.update(time_files)
            
            # Generate similarity matrix
            if self.include_similarity_matrix and cluster_analysis:
                similarity_files = self._generate_similarity_matrix(cluster_analysis, output_dir)
                report_files.update(similarity_files)
            
            # Generate HTML report
            if 'html' in self.output_formats:
                html_file = self._generate_html_report(
                    data_summary, cluster_analysis, llm_analysis, report_files, output_dir, timestamp
                )
                report_files['html_report'] = html_file
            
            # Generate CSV exports
            if 'csv' in self.output_formats:
                csv_files = self._generate_csv_exports(data_summary, cluster_analysis, output_dir, timestamp)
                report_files.update(csv_files)
            
            # Generate JSON exports
            if 'json' in self.output_formats:
                json_files = self._generate_json_exports(data_summary, cluster_analysis, llm_analysis, output_dir, timestamp)
                report_files.update(json_files)
            
            # Generate executive summary
            executive_summary = self._generate_executive_summary(data_summary, cluster_analysis)
            report_files['executive_summary'] = executive_summary
            
            logger.info(f"Generated comprehensive report with {len(report_files)} files")
            return report_files
            
        except Exception as e:
            logger.error(f"Error generating comprehensive report: {e}")
            raise

    def _generate_visualizations(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any], 
        output_dir: str
    ) -> Dict[str, str]:
        """Generate various visualizations for the report"""
        try:
            viz_files = {}
            
            # 1. Topic Distribution Pie Chart
            if 'topic_distribution' in data_summary:
                fig, ax = plt.subplots(figsize=(10, 8))
                topics = list(data_summary['topic_distribution'].keys())
                counts = list(data_summary['topic_distribution'].values())
                
                colors = plt.cm.Set3(np.linspace(0, 1, len(topics)))
                wedges, texts, autotexts = ax.pie(counts, labels=topics, autopct='%1.1f%%', colors=colors)
                
                ax.set_title('Conversation Topic Distribution', fontsize=16, fontweight='bold')
                plt.tight_layout()
                
                topic_file = os.path.join(output_dir, "topic_distribution.png")
                plt.savefig(topic_file, dpi=300, bbox_inches='tight')
                plt.close()
                viz_files['topic_distribution'] = topic_file
            
            # 2. Priority Distribution Bar Chart
            if 'priority_distribution' in data_summary:
                fig, ax = plt.subplots(figsize=(10, 6))
                priorities = list(data_summary['priority_distribution'].keys())
                counts = list(data_summary['priority_distribution'].values())
                
                bars = ax.bar(priorities, counts, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
                ax.set_title('Conversation Priority Distribution', fontsize=16, fontweight='bold')
                ax.set_xlabel('Priority Level', fontsize=12)
                ax.set_ylabel('Number of Conversations', fontsize=12)
                
                # Add value labels on bars
                for bar, count in zip(bars, counts):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{count}', ha='center', va='bottom')
                
                plt.tight_layout()
                
                priority_file = os.path.join(output_dir, "priority_distribution.png")
                plt.savefig(priority_file, dpi=300, bbox_inches='tight')
                plt.close()
                viz_files['priority_distribution'] = priority_file
            
            # 3. Satisfaction Score Distribution
            if 'satisfaction_scores' in data_summary:
                fig, ax = plt.subplots(figsize=(10, 6))
                satisfaction_scores = data_summary['satisfaction_scores']
                
                ax.hist(satisfaction_scores, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
                ax.set_title('Customer Satisfaction Score Distribution', fontsize=16, fontweight='bold')
                ax.set_xlabel('Satisfaction Score (1-5)', fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                ax.axvline(np.mean(satisfaction_scores), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(satisfaction_scores):.2f}')
                ax.legend()
                
                plt.tight_layout()
                
                satisfaction_file = os.path.join(output_dir, "satisfaction_distribution.png")
                plt.savefig(satisfaction_file, dpi=300, bbox_inches='tight')
                plt.close()
                viz_files['satisfaction_distribution'] = satisfaction_file
            
            # 4. Cluster Analysis Visualization
            if 'cluster_statistics' in cluster_analysis:
                cluster_stats = cluster_analysis['cluster_statistics']
                
                # Cluster size vs average duration
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                
                # Cluster sizes
                cluster_ids = list(cluster_stats.keys())
                cluster_sizes = [cluster_stats[cid]['size'] for cid in cluster_ids]
                
                ax1.bar(range(len(cluster_ids)), cluster_sizes, color='lightcoral')
                ax1.set_title('Cluster Sizes', fontsize=14, fontweight='bold')
                ax1.set_xlabel('Cluster ID', fontsize=12)
                ax1.set_ylabel('Number of Conversations', fontsize=12)
                ax1.set_xticks(range(len(cluster_ids)))
                ax1.set_xticklabels([f'Cluster {cid}' for cid in cluster_ids])
                
                # Average duration per cluster
                avg_durations = [cluster_stats[cid]['avg_duration'] for cid in cluster_ids]
                
                ax2.bar(range(len(cluster_ids)), avg_durations, color='lightblue')
                ax2.set_title('Average Duration per Cluster', fontsize=14, fontweight='bold')
                ax2.set_xlabel('Cluster ID', fontsize=12)
                ax2.set_ylabel('Duration (minutes)', fontsize=12)
                ax2.set_xticks(range(len(cluster_ids)))
                ax2.set_xticklabels([f'Cluster {cid}' for cid in cluster_ids])
                
                plt.tight_layout()
                
                cluster_file = os.path.join(output_dir, "cluster_analysis.png")
                plt.savefig(cluster_file, dpi=300, bbox_inches='tight')
                plt.close()
                viz_files['cluster_analysis'] = cluster_file
            
            logger.info(f"Generated {len(viz_files)} visualization files")
            return viz_files
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            return {}

    def _generate_wordclouds(
        self, 
        llm_analysis: List[Dict[str, Any]], 
        output_dir: str
    ) -> Dict[str, str]:
        """Generate word clouds from LLM analysis results"""
        try:
            wordcloud_files = {}
            
            # Extract text content for word cloud generation
            all_text = ""
            for analysis in llm_analysis:
                if 'analysis_result' in analysis and 'raw_response' in analysis['analysis_result']:
                    all_text += " " + analysis['analysis_result']['raw_response']
                elif 'analysis_result' in analysis:
                    # Convert analysis result to text
                    result_text = json.dumps(analysis['analysis_result'])
                    all_text += " " + result_text
            
            if all_text.strip():
                # Generate word cloud
                wordcloud = WordCloud(
                    width=1200, 
                    height=800, 
                    background_color='white',
                    max_words=200,
                    colormap='viridis',
                    contour_width=3,
                    contour_color='steelblue'
                ).generate(all_text)
                
                plt.figure(figsize=(15, 10))
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.axis('off')
                plt.title('Common Themes in Customer Conversations', fontsize=20, fontweight='bold', pad=20)
                
                wordcloud_file = os.path.join(output_dir, "conversation_themes_wordcloud.png")
                plt.savefig(wordcloud_file, dpi=300, bbox_inches='tight')
                plt.close()
                wordcloud_files['wordcloud'] = wordcloud_file
            
            logger.info(f"Generated {len(wordcloud_files)} wordcloud files")
            return wordcloud_files
            
        except Exception as e:
            logger.error(f"Error generating wordclouds: {e}")
            return {}

    def _generate_time_analysis(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any], 
        output_dir: str
    ) -> Dict[str, str]:
        """Generate time-based analysis visualizations"""
        try:
            time_files = {}
            
            # 1. Time spent per topic
            if 'topic_distribution' in data_summary and 'cluster_statistics' in cluster_analysis:
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Calculate total time per topic from clusters
                topic_time = {}
                cluster_stats = cluster_analysis['cluster_statistics']
                
                for cluster_id, stats in cluster_stats.items():
                    dominant_topic = stats['topics'][0][0] if stats['topics'] else 'unknown'
                    total_time = stats['total_duration_hours']
                    
                    if dominant_topic in topic_time:
                        topic_time[dominant_topic] += total_time
                    else:
                        topic_time[dominant_topic] = total_time
                
                # Create horizontal bar chart
                topics = list(topic_time.keys())
                times = list(topic_time.values())
                
                y_pos = np.arange(len(topics))
                bars = ax.barh(y_pos, times, color='lightgreen')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(topics)
                ax.set_xlabel('Total Time (hours)', fontsize=12)
                ax.set_title('Total Time Spent per Conversation Topic', fontsize=16, fontweight='bold')
                
                # Add value labels
                for i, (bar, time_val) in enumerate(zip(bars, times)):
                    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                           f'{time_val:.1f}h', ha='left', va='center')
                
                plt.tight_layout()
                
                time_topic_file = os.path.join(output_dir, "time_per_topic.png")
                plt.savefig(time_topic_file, dpi=300, bbox_inches='tight')
                plt.close()
                time_files['time_per_topic'] = time_topic_file
            
            # 2. Duration distribution
            if 'duration_distribution' in data_summary:
                fig, ax = plt.subplots(figsize=(10, 6))
                
                durations = data_summary['duration_distribution']
                ax.hist(durations, bins=30, color='lightcoral', alpha=0.7, edgecolor='black')
                ax.set_title('Conversation Duration Distribution', fontsize=16, fontweight='bold')
                ax.set_xlabel('Duration (minutes)', fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                
                # Add statistics
                mean_duration = np.mean(durations)
                median_duration = np.median(durations)
                ax.axvline(mean_duration, color='red', linestyle='--', 
                          label=f'Mean: {mean_duration:.1f} min')
                ax.axvline(median_duration, color='blue', linestyle='--', 
                          label=f'Median: {median_duration:.1f} min')
                ax.legend()
                
                plt.tight_layout()
                
                duration_file = os.path.join(output_dir, "duration_distribution.png")
                plt.savefig(duration_file, dpi=300, bbox_inches='tight')
                plt.close()
                time_files['duration_distribution'] = duration_file
            
            logger.info(f"Generated {len(time_files)} time analysis files")
            return time_files
            
        except Exception as e:
            logger.error(f"Error generating time analysis: {e}")
            return {}

    def _generate_similarity_matrix(
        self, 
        cluster_analysis: Dict[str, Any], 
        output_dir: str
    ) -> Dict[str, str]:
        """Generate similarity matrix visualization"""
        try:
            similarity_files = {}
            
            if 'cluster_statistics' in cluster_analysis:
                cluster_stats = cluster_analysis['cluster_statistics']
                cluster_ids = list(cluster_stats.keys())
                
                if len(cluster_ids) > 1:
                    # Create similarity matrix based on topic overlap
                    similarity_matrix = np.zeros((len(cluster_ids), len(cluster_ids)))
                    
                    for i, cid1 in enumerate(cluster_ids):
                        for j, cid2 in enumerate(cluster_ids):
                            if i == j:
                                similarity_matrix[i][j] = 1.0
                            else:
                                # Calculate similarity based on topic overlap
                                topics1 = set([t[0] for t in cluster_stats[cid1]['topics']])
                                topics2 = set([t[0] for t in cluster_stats[cid2]['topics']])
                                
                                if topics1 and topics2:
                                    overlap = len(topics1.intersection(topics2))
                                    union = len(topics1.union(topics2))
                                    similarity_matrix[i][j] = overlap / union if union > 0 else 0
                    
                    # Create heatmap
                    fig, ax = plt.subplots(figsize=(10, 8))
                    im = ax.imshow(similarity_matrix, cmap='YlOrRd', vmin=0, vmax=1)
                    
                    # Add labels
                    ax.set_xticks(range(len(cluster_ids)))
                    ax.set_yticks(range(len(cluster_ids)))
                    ax.set_xticklabels([f'Cluster {cid}' for cid in cluster_ids])
                    ax.set_yticklabels([f'Cluster {cid}' for cid in cluster_ids])
                    
                    # Add colorbar
                    cbar = ax.figure.colorbar(im, ax=ax)
                    cbar.ax.set_ylabel('Similarity Score', rotation=-90, va="bottom")
                    
                    # Add text annotations
                    for i in range(len(cluster_ids)):
                        for j in range(len(cluster_ids)):
                            text = ax.text(j, i, f'{similarity_matrix[i, j]:.2f}',
                                         ha="center", va="center", color="black")
                    
                    ax.set_title('Cluster Similarity Matrix', fontsize=16, fontweight='bold')
                    plt.tight_layout()
                    
                    similarity_file = os.path.join(output_dir, "cluster_similarity_matrix.png")
                    plt.savefig(similarity_file, dpi=300, bbox_inches='tight')
                    plt.close()
                    similarity_files['similarity_matrix'] = similarity_file
            
            logger.info(f"Generated {len(similarity_files)} similarity matrix files")
            return similarity_files
            
        except Exception as e:
            logger.error(f"Error generating similarity matrix: {e}")
            return {}

    def _generate_html_report(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any], 
        llm_analysis: Optional[List[Dict[str, Any]]], 
        viz_files: Dict[str, str], 
        output_dir: str, 
        timestamp: str
    ) -> str:
        """Generate comprehensive HTML report"""
        try:
            # Create HTML content
            html_content = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Customer Conversation Analysis Report - {timestamp}</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                    .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
                    h1 {{ color: #2c3e50; text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                    h2 {{ color: #34495e; border-left: 4px solid #3498db; padding-left: 15px; }}
                    h3 {{ color: #7f8c8d; }}
                    .metric {{ background-color: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; border-left: 4px solid #3498db; }}
                    .metric-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
                    .metric-label {{ color: #7f8c8d; font-size: 14px; }}
                    .visualization {{ text-align: center; margin: 20px 0; }}
                    .visualization img {{ max-width: 100%; height: auto; border-radius: 5px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
                    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                    th {{ background-color: #3498db; color: white; }}
                    tr:nth-child(even) {{ background-color: #f2f2f2; }}
                    .summary-box {{ background-color: #e8f5e8; border: 1px solid #4caf50; border-radius: 5px; padding: 15px; margin: 15px 0; }}
                    .insight-box {{ background-color: #fff3cd; border: 1px solid #ffc107; border-radius: 5px; padding: 15px; margin: 15px 0; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>Customer Conversation Analysis Report</h1>
                    <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    
                    <h2>Executive Summary</h2>
                    <div class="summary-box">
                        <p><strong>Total Conversations:</strong> {data_summary.get('total_conversations', 'N/A')}</p>
                        <p><strong>Total Duration:</strong> {data_summary.get('total_duration_hours', 'N/A'):.2f} hours</p>
                        <p><strong>Average Satisfaction:</strong> {data_summary.get('average_satisfaction', 'N/A'):.2f}/5.0</p>
                        <p><strong>Total Clusters:</strong> {cluster_analysis.get('overall_statistics', {}).get('total_clusters', 'N/A')}</p>
                    </div>
                    
                    <h2>Key Metrics</h2>
                    <div class="metric">
                        <div class="metric-value">{data_summary.get('total_conversations', 'N/A')}</div>
                        <div class="metric-label">Total Conversations</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{data_summary.get('total_messages', 'N/A')}</div>
                        <div class="metric-label">Total Messages</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{data_summary.get('total_duration_hours', 'N/A'):.1f}h</div>
                        <div class="metric-label">Total Duration</div>
                    </div>
                    
                    <h2>Topic Distribution</h2>
                    <div class="visualization">
                        <img src="{os.path.basename(viz_files.get('topic_distribution', ''))}" alt="Topic Distribution">
                    </div>
                    
                    <h2>Priority Distribution</h2>
                    <div class="visualization">
                        <img src="{os.path.basename(viz_files.get('priority_distribution', ''))}" alt="Priority Distribution">
                    </div>
                    
                    <h2>Cluster Analysis</h2>
                    <div class="visualization">
                        <img src="{os.path.basename(viz_files.get('cluster_analysis', ''))}" alt="Cluster Analysis">
                    </div>
                    
                    <h2>Time Analysis</h2>
                    <div class="visualization">
                        <img src="{os.path.basename(viz_files.get('time_per_topic', ''))}" alt="Time per Topic">
                    </div>
                    
                    <h2>Key Insights</h2>
                    <div class="insight-box">
                        <h3>Top Conversation Categories</h3>
                        <ul>
            """
            
            # Add top topics
            if 'topic_distribution' in data_summary:
                top_topics = sorted(data_summary['topic_distribution'].items(), key=lambda x: x[1], reverse=True)[:5]
                for topic, count in top_topics:
                    html_content += f"<li><strong>{topic.replace('_', ' ').title()}:</strong> {count} conversations</li>"
            
            html_content += """
                        </ul>
                    </div>
                    
                    <div class="insight-box">
                        <h3>Time Spent Analysis</h3>
                        <p>Understanding where customer service time is spent helps optimize resource allocation and improve efficiency.</p>
                    </div>
                    
                    <h2>Recommendations</h2>
                    <ul>
                        <li>Focus on high-priority conversations to improve customer satisfaction</li>
                        <li>Analyze clusters to identify common patterns and optimize responses</li>
                        <li>Monitor satisfaction scores to track improvement over time</li>
                        <li>Use insights to train agents and improve conversation quality</li>
                    </ul>
                </div>
            </body>
            </html>
            """
            
            # Save HTML file
            html_file = os.path.join(output_dir, f"conversation_analysis_report_{timestamp}.html")
            with open(html_file, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            logger.info(f"Generated HTML report: {html_file}")
            return html_file
            
        except Exception as e:
            logger.error(f"Error generating HTML report: {e}")
            raise

    def _generate_csv_exports(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any], 
        output_dir: str, 
        timestamp: str
    ) -> Dict[str, str]:
        """Generate CSV exports of analysis results"""
        try:
            csv_files = {}
            
            # 1. Topic distribution CSV
            if 'topic_distribution' in data_summary:
                topic_df = pd.DataFrame([
                    {'topic': topic, 'count': count, 'percentage': count/sum(data_summary['topic_distribution'].values())*100}
                    for topic, count in data_summary['topic_distribution'].items()
                ])
                
                topic_file = os.path.join(output_dir, f"topic_distribution_{timestamp}.csv")
                topic_df.to_csv(topic_file, index=False)
                csv_files['topic_distribution'] = topic_file
            
            # 2. Cluster statistics CSV
            if 'cluster_statistics' in cluster_analysis:
                cluster_data = []
                for cluster_id, stats in cluster_analysis['cluster_statistics'].items():
                    cluster_data.append({
                        'cluster_id': cluster_id,
                        'size': stats['size'],
                        'dominant_topic': stats['topics'][0][0] if stats['topics'] else 'unknown',
                        'avg_duration_minutes': stats['avg_duration'],
                        'avg_satisfaction': stats['avg_satisfaction'],
                        'total_duration_hours': stats['total_duration_hours']
                    })
                
                cluster_df = pd.DataFrame(cluster_data)
                cluster_file = os.path.join(output_dir, f"cluster_statistics_{timestamp}.csv")
                cluster_df.to_csv(cluster_file, index=False)
                csv_files['cluster_statistics'] = cluster_file
            
            # 3. Priority distribution CSV
            if 'priority_distribution' in data_summary:
                priority_df = pd.DataFrame([
                    {'priority': priority, 'count': count}
                    for priority, count in data_summary['priority_distribution'].items()
                ])
                
                priority_file = os.path.join(output_dir, f"priority_distribution_{timestamp}.csv")
                priority_df.to_csv(priority_file, index=False)
                csv_files['priority_distribution'] = priority_file
            
            logger.info(f"Generated {len(csv_files)} CSV export files")
            return csv_files
            
        except Exception as e:
            logger.error(f"Error generating CSV exports: {e}")
            return {}

    def _generate_json_exports(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any], 
        llm_analysis: Optional[List[Dict[str, Any]]], 
        output_dir: str, 
        timestamp: str
    ) -> Dict[str, str]:
        """Generate JSON exports of analysis results"""
        try:
            json_files = {}
            
            # 1. Complete analysis results
            complete_results = {
                'data_summary': data_summary,
                'cluster_analysis': cluster_analysis,
                'llm_analysis': llm_analysis,
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'timestamp': timestamp,
                    'version': '1.0'
                }
            }
            
            complete_file = os.path.join(output_dir, f"complete_analysis_{timestamp}.json")
            with open(complete_file, 'w') as f:
                json.dump(complete_results, f, indent=2, default=str)
            json_files['complete_analysis'] = complete_file
            
            # 2. Cluster analysis only
            cluster_file = os.path.join(output_dir, f"cluster_analysis_{timestamp}.json")
            with open(cluster_file, 'w') as f:
                json.dump(cluster_analysis, f, indent=2, default=str)
            json_files['cluster_analysis'] = cluster_file
            
            logger.info(f"Generated {len(json_files)} JSON export files")
            return json_files
            
        except Exception as e:
            logger.error(f"Error generating JSON exports: {e}")
            return {}

    def _generate_executive_summary(
        self, 
        data_summary: Dict[str, Any], 
        cluster_analysis: Dict[str, Any]
    ) -> str:
        """Generate executive summary text"""
        try:
            total_conversations = data_summary.get('total_conversations', 0)
            total_duration = data_summary.get('total_duration_hours', 0)
            avg_satisfaction = data_summary.get('average_satisfaction', 0)
            total_clusters = cluster_analysis.get('overall_statistics', {}).get('total_clusters', 0)
            
            # Find top topics
            top_topics = []
            if 'topic_distribution' in data_summary:
                top_topics = sorted(data_summary['topic_distribution'].items(), key=lambda x: x[1], reverse=True)[:3]
            
            # Find top clusters by size
            top_clusters = []
            if 'cluster_statistics' in cluster_analysis:
                cluster_stats = cluster_analysis['cluster_statistics']
                top_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['size'], reverse=True)[:3]
            
            summary = f"""
EXECUTIVE SUMMARY - Customer Conversation Analysis
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

OVERVIEW:
- Total Conversations Analyzed: {total_conversations:,}
- Total Time Spent: {total_duration:.1f} hours
- Average Customer Satisfaction: {avg_satisfaction:.2f}/5.0
- Conversation Clusters Identified: {total_clusters}

TOP CONVERSATION TOPICS:
"""
            
            for topic, count in top_topics:
                percentage = (count / total_conversations) * 100
                summary += f"- {topic.replace('_', ' ').title()}: {count:,} conversations ({percentage:.1f}%)\n"
            
            summary += "\nLARGEST CONVERSATION CLUSTERS:\n"
            for cluster_id, stats in top_clusters:
                summary += f"- Cluster {cluster_id}: {stats['size']} conversations, {stats['total_duration_hours']:.1f} hours\n"
            
            summary += f"""
KEY INSIGHTS:
1. The analysis identified {total_clusters} distinct conversation patterns
2. Top topics represent {(sum([count for _, count in top_topics]) / total_conversations * 100):.1f}% of all conversations
3. Average conversation duration: {data_summary.get('average_duration_minutes', 0):.1f} minutes
4. Total messages processed: {data_summary.get('total_messages', 0):,}

RECOMMENDATIONS:
1. Focus resources on the top conversation topics to improve efficiency
2. Analyze cluster patterns to optimize agent training and response templates
3. Monitor satisfaction scores to track improvement over time
4. Use insights to develop proactive customer service strategies
"""
            
            # Save executive summary
            summary_file = os.path.join("reports", f"executive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
            os.makedirs("reports", exist_ok=True)
            
            with open(summary_file, 'w') as f:
                f.write(summary)
            
            logger.info(f"Generated executive summary: {summary_file}")
            return summary_file
            
        except Exception as e:
            logger.error(f"Error generating executive summary: {e}")
            raise

    def open_report_in_browser(self, html_file: str):
        """Open the HTML report in the default web browser"""
        try:
            webbrowser.open(f'file://{os.path.abspath(html_file)}')
            logger.info(f"Opened report in browser: {html_file}")
        except Exception as e:
            logger.error(f"Error opening report in browser: {e}")

if __name__ == "__main__":
    # Example usage
    config = {
        'reporting': {
            'output_format': ['html', 'csv', 'json'],
            'include_visualizations': True,
            'include_wordclouds': True,
            'include_time_analysis': True,
            'include_similarity_matrix': True
        }
    }
    
    generator = ConversationReportGenerator(config)
    print("ConversationReportGenerator initialized successfully")

