# Entropy Core

A Python library for analyzing entropy in neural network training data.

## Installation

```bash
pip install entropy-core
```

## Quick Start

```python
from entropy_core import EntropyAnalyzer, Capability评估

# Analyze training data entropy
analyzer = EntropyAnalyzer()
entropy = analyzer.calculate_entropy(training_data)

# Check capability preservation
cap = Capability评估()
if cap.is_preserved(entropy):
    print("Training data maintains capability")
```

## Documentation

See [Full Documentation](https://github.com/oraclemessiah/entropy-core/wiki)

## License

MIT