# Code Style Guide

This document captures the current coding style used across the repository and should be followed for new code.

## Language and Scope

- Primary language: Python 3.10+.
- Main source code lives under `src/inference_server/`.
- Tests live under `tests/`.

## Formatting

- Use 4 spaces for indentation.
- Keep one class or function responsibility clear and small.
- Prefer readable multi-line argument formatting for longer calls.
- Keep line breaks and spacing consistent within each file.

## Naming

- Use `snake_case` for functions, methods, variables, and module names.
- Use `PascalCase` for classes (for example: `Generator`, `Scheduler`, `Request`).
- Use `UPPER_SNAKE_CASE` for constants when introduced.

## Imports

- Group imports at the top of the file.
- Prefer absolute package imports from `inference_server` modules.
- Avoid unused imports.

## Type Hints and Data Models

- Add type hints for public function parameters and return values where practical.
- Use `dataclass` for structured request/state containers.
- For mutable dataclass defaults, use `field(default_factory=...)`.

## Control Flow and State

- Keep request lifecycle explicit using `RequestState` values.
- Keep scheduling and generation state transitions easy to trace.
- Prefer early returns for terminal conditions.

## Error Handling and Validation

- Validate critical runtime inputs (for example temperature/penalty bounds).
- Raise clear `ValueError` messages for invalid parameters.

## Tests

- Add or update tests in `tests/` for behavior changes.
- Keep tests focused and deterministic (use monkeypatch/mocks where needed).

## Documentation

- Keep README and docs aligned with behavior changes.
- Add brief, purposeful comments only where logic is non-obvious.
