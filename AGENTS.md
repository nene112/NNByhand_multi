# Repository Guidelines

## Project Structure & Module Organization

This repository is a compact C++ neural-network playground. Core implementation lives in the root headers: `NN_Byhand.hpp` for the original handwritten network and `NN_Flexible.hpp` for the configurable network used by the demos. `main.cpp` contains the primary demonstration and regression-style exercises. `test_save_load.cpp` is a standalone save/load verification program. `generate_report.py` post-processes results, while `test_results.txt` stores sample output. Build configuration is in `CMakeLists.txt`; Windows convenience testing is in `run_tests.bat`.

## Build, Test, and Development Commands

Use an out-of-source CMake build:

```sh
cmake -S . -B build
cmake --build build
```

Run the built executable:

```sh
./build/NNByhand
```

On Windows, `run_tests.bat` runs `build\Debug\NNByhand.exe`, redirects output to `test_output.txt`, and prints it. If adding more `.cpp` files with `main()`, update `CMakeLists.txt` first; it currently globs all root `*.cpp` files into one executable.

## Coding Style & Naming Conventions

Use C++17. Follow the current style: 4-space indentation, braces on the same line for functions and control blocks, `snake_case` for free functions such as `test_xor`, and descriptive class names such as `FlexibleNN`. Prefer standard-library containers (`std::vector`) and keep examples readable over overly abstract. Comments may be English or Chinese, but new comments should be concise and explain intent, not obvious syntax.

## Testing Guidelines

Tests are executable demos rather than a formal unit-test framework. Add focused test functions in `main.cpp` for behavior checks, or create separate standalone test programs only after adjusting CMake targets. Keep output deterministic where practical and include numerical tolerances for floating-point comparisons, as in save/load checks using `1e-10` or `1e-6`.

## Commit & Pull Request Guidelines

This directory has no Git history, so use conventional, imperative commit subjects such as `Add save/load regression test` or `Fix flexible network initialization`. Pull requests should include a short summary, commands run, observed output changes, and any generated files such as `test_output.txt` or updated reports. Link related issues when available and call out changes to training parameters or expected numerical tolerances.

## Security & Configuration Tips

Do not commit large generated models, local build directories, or machine-specific paths. Keep generated artifacts clearly named, for example `xor_model.txt` or `test_output.txt`, and document whether they are reference outputs or disposable local files.
