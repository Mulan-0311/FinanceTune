# Contributing to FinanceTune

Thank you for your interest in contributing!

## Development Setup

1. Fork the repository
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt -r requirements-ml.txt`
5. Install pre-commit hooks: `pre-commit install`

## Making Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Run tests: `pytest`
4. Run linters: `black . && isort .`
5. Commit your changes with conventional commit messages
6. Push and create a Pull Request

## Commit Message Convention

We use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `style:` Formatting changes
- `refactor:` Code restructuring
- `test:` Test additions/changes
- `chore:` Maintenance tasks

## Code Style

- Follow PEP 8
- Use type hints
- Add docstrings for public APIs
- Keep functions small and focused

## Testing

- Write tests for new features
- Maintain test coverage above 80%
- Run `pytest --cov=src --cov=backend` to check coverage
