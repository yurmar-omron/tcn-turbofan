# Project Development Conventions

- Target Python 3.12. Add type hints, follow PEP 8, and use meaningful names.
- Write modular, reusable code. Add docstrings to public functions and classes.
- Use `pathlib` for filesystem operations; avoid hard-coded absolute paths.
- Use logging rather than `print()` in production modules.
- Use `pytest` for unit tests, and run relevant tests after implementation. For testing content of code in functions/, name test files starting with `test_` and test functions starting with `test_` keeping the rest of the name descriptive and using the same names as files and modules they test from the functions/.
- Keep data loading, preprocessing, model architecture, training, and evaluation in separate modules.
- Never silently suppress exceptions. Document assumptions and non-obvious decisions.
- Use reproducible random seeds for machine-learning experiments.
- Treat raw datasets as immutable; do not modify them.