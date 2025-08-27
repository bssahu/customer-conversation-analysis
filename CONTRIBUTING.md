# 🤝 Contributing to Customer Conversation Analysis

Thank you for your interest in contributing to our project! This document provides guidelines and information for contributors.

## 🚀 Quick Start

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/yourusername/customer-conversation-analysis.git`
3. **Create** a feature branch: `git checkout -b feature/amazing-feature`
4. **Make** your changes
5. **Test** your changes
6. **Commit** with a clear message: `git commit -m "Add amazing feature"`
7. **Push** to your branch: `git push origin feature/amazing-feature`
8. **Open** a Pull Request

## 📋 What We're Looking For

### 🆕 New Features
- **Data Sources**: Support for new conversation data formats
- **Clustering Algorithms**: Additional clustering methods
- **Visualizations**: New chart types and report formats
- **AI Models**: Integration with other LLM providers
- **Performance**: Optimizations for large datasets

### 🐛 Bug Fixes
- **Error Handling**: Better error messages and recovery
- **Edge Cases**: Handling unusual data formats
- **Performance**: Memory and CPU optimizations
- **Compatibility**: Support for different Python versions

### 📚 Documentation
- **Code Comments**: Clear explanations of complex algorithms
- **API Documentation**: Better function and class documentation
- **Tutorials**: Step-by-step guides for common use cases
- **Examples**: Sample data and configuration files

## 🛠️ Development Setup

### Prerequisites
- Python 3.8+
- Docker and Docker Compose
- Git

### Local Development
```bash
# Clone and setup
git clone https://github.com/yourusername/customer-conversation-analysis.git
cd customer-conversation-analysis

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Start Qdrant
docker-compose -f docker/docker-compose-qdrant-only.yml up -d

# Run tests
python -m pytest tests/
```

### Development Dependencies
```bash
# Install development tools
pip install pytest pytest-cov black flake8 mypy pre-commit

# Setup pre-commit hooks
pre-commit install
```

## 🧪 Testing

### Running Tests
```bash
# Run all tests
python -m pytest

# Run with coverage
python -m pytest --cov=src

# Run specific test file
python -m pytest tests/test_clustering.py

# Run with verbose output
python -m pytest -v
```

### Writing Tests
- **Test files** should be named `test_*.py`
- **Test functions** should be named `test_*`
- **Use descriptive names** that explain what is being tested
- **Test both success and failure cases**
- **Mock external dependencies** (APIs, databases)

### Example Test
```python
def test_conversation_generation():
    """Test that conversations are generated with correct structure"""
    config = {'num_conversations': 10}
    generator = ConversationDataGenerator(config)
    conversations = generator.generate_dataset()
    
    assert len(conversations) == 10
    assert all('id' in conv for conv in conversations)
    assert all('messages' in conv for conv in conversations)
```

## 📝 Code Style

### Python Style Guide
We follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) with some modifications:

- **Line length**: 88 characters (Black formatter)
- **Import sorting**: Use `isort` or organize manually
- **Type hints**: Use type hints for function parameters and return values
- **Docstrings**: Use Google-style docstrings

### Code Formatting
```bash
# Format code with Black
black src/ tests/

# Sort imports
isort src/ tests/

# Check code style
flake8 src/ tests/

# Type checking
mypy src/
```

### Example Code Style
```python
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd


def analyze_conversations(
    conversations: List[Dict[str, Any]], 
    algorithm: str = "hdbscan"
) -> Dict[str, Any]:
    """Analyze conversations using specified clustering algorithm.
    
    Args:
        conversations: List of conversation dictionaries
        algorithm: Clustering algorithm to use
        
    Returns:
        Dictionary containing analysis results
        
    Raises:
        ValueError: If algorithm is not supported
    """
    if algorithm not in ["hdbscan", "kmeans", "dbscan"]:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    # Your analysis code here
    return {"algorithm": algorithm, "results": {}}
```

## 🔍 Code Review Process

### Pull Request Guidelines
1. **Clear title** describing the change
2. **Detailed description** of what was changed and why
3. **Related issues** linked with `#issue_number`
4. **Screenshots** for UI changes
5. **Test coverage** for new features

### Review Checklist
- [ ] Code follows style guidelines
- [ ] Tests pass and cover new functionality
- [ ] Documentation is updated
- [ ] No breaking changes (or clearly documented)
- [ ] Performance impact considered
- [ ] Security implications reviewed

## 📚 Documentation

### Code Documentation
- **Functions**: Document parameters, return values, and exceptions
- **Classes**: Document attributes and methods
- **Modules**: Document purpose and usage
- **Examples**: Include usage examples in docstrings

### API Documentation
- **Endpoints**: Document all API endpoints
- **Parameters**: Document request/response formats
- **Examples**: Include curl commands and responses
- **Error Codes**: Document all possible error responses

## 🚀 Release Process

### Versioning
We use [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking changes
- **MINOR**: New features, backward compatible
- **PATCH**: Bug fixes, backward compatible

### Release Steps
1. **Update version** in `__init__.py` and `config.yaml`
2. **Update CHANGELOG.md** with new features and fixes
3. **Create release branch**: `git checkout -b release/v1.2.0`
4. **Tag release**: `git tag -a v1.2.0 -m "Release version 1.2.0"`
5. **Push tags**: `git push origin --tags`
6. **Create GitHub release** with release notes

## 🐛 Reporting Issues

### Bug Report Template
```markdown
**Description**
Clear description of the bug

**Steps to Reproduce**
1. Step 1
2. Step 2
3. Step 3

**Expected Behavior**
What should happen

**Actual Behavior**
What actually happens

**Environment**
- OS: [e.g., macOS 12.0]
- Python: [e.g., 3.9.7]
- Version: [e.g., 1.2.0]

**Additional Context**
Any other information that might help
```

### Feature Request Template
```markdown
**Problem Statement**
Clear description of the problem you're trying to solve

**Proposed Solution**
Description of the feature you'd like to see

**Alternative Solutions**
Any other approaches you've considered

**Additional Context**
Any other information that might help
```

## 💡 Getting Help

### Communication Channels
- **GitHub Issues**: For bugs and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Email**: For security issues or private matters

### Before Asking
1. **Check existing issues** for similar problems
2. **Read the documentation** thoroughly
3. **Search the codebase** for relevant code
4. **Try to reproduce** the issue in a minimal example

## 🙏 Recognition

Contributors will be recognized in:
- **README.md** contributors section
- **Release notes** for each version
- **GitHub contributors** page
- **Project documentation**

## 📄 License

By contributing to this project, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to Customer Conversation Analysis! 🎉**

Your contributions help make this project better for everyone in the community.
