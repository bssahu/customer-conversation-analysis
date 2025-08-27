#!/bin/bash

# GitHub Repository Setup Script for Customer Conversation Analysis

set -e

echo "🚀 Setting up GitHub repository for Customer Conversation Analysis"
echo "================================================================"

# Check if git is installed
if ! command -v git &> /dev/null; then
    echo "❌ Git is not installed. Please install Git first."
    exit 1
fi

# Check if we're in a git repository
if [ ! -d ".git" ]; then
    echo "📁 Initializing Git repository..."
    git init
else
    echo "✅ Git repository already exists"
fi

# Add all files
echo "📝 Adding files to Git..."
git add .

# Create initial commit
echo "💾 Creating initial commit..."
git commit -m "Initial commit: Customer Conversation Analysis System

- Advanced AI-powered conversation analysis
- Vector database integration with Qdrant
- Clustering algorithms (HDBSCAN, UMAP)
- LLM integration with Claude Sonnet
- Comprehensive reporting system
- Docker containerization
- Complete testing framework"

echo ""
echo "🎉 Repository setup complete!"
echo ""
echo "Next steps:"
echo "1. Create a new repository on GitHub:"
echo "   https://github.com/new"
echo ""
echo "2. Add the remote origin:"
echo "   git remote add origin https://github.com/YOUR_USERNAME/customer-conversation-analysis.git"
echo ""
echo "3. Push to GitHub:"
echo "   git branch -M main"
echo "   git push -u origin main"
echo ""
echo "4. Update the following files with your GitHub username:"
echo "   - README.md"
echo "   - CONTRIBUTING.md"
echo "   - CHANGELOG.md"
echo "   - setup.py"
echo ""
echo "5. Enable GitHub Actions in your repository settings"
echo ""
echo "6. Set up environment secrets for CI/CD (if needed)"
echo ""
echo "Happy coding! 🚀"
