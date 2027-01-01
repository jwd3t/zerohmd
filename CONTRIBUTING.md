# Contributing to Free-Hands

Thank you for your interest in contributing to **Free-Hands**!

## Development Setup

1. **Prerequisites:** Windows 10/11 (x64), Python 3.12 (`uv`), CMake >= 3.24, Visual Studio Build Tools (MSVC C++20).
2. **Install Python dependencies:**
   ```powershell
   uv sync --extra dev
   ```
3. **Build the native C++20 SteamVR driver:**
   ```powershell
   cmake -S driver -B driver/build -A x64
   cmake --build driver/build --config Release
   ```

## Verification Before Committing

Run all linters and tests before opening a pull request:

```powershell
uv run ruff check engine/ tests/ tools/
uv run pytest tests/ -v
.\driver\build\Release\freehands_driver_tests.exe
```

## Commit Message Convention

This repository follows [Conventional Commits 1.0.0](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <short imperative summary>
```

Common types:
- `feat`: A new feature (e.g., `feat(ui): add anatomical hand guides to calibration wizard`)
- `fix`: A bug fix (e.g., `fix(tracking): use signed sagittal flexion to prevent false finger curls`)
- `docs`: Documentation only changes
- `refactor`: Code change that neither fixes a bug nor adds a feature
- `perf`: Performance improvement
- `test`: Adding or updating tests
- `ci`: CI/CD workflow changes
- `chore`: Build process, tooling, or maintenance tasks

## Versioning & Releases

Free-Hands follows [Semantic Versioning](https://semver.org/) and maintains a [Keep a Changelog](CHANGELOG.md) file.
