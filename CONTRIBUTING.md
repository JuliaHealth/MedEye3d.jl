# Contributing Guidelines

Thanks for taking the time to contribute to MedEye3d.jl! ❤️

We appreciate your interest in improving this project. Before you start contributing, please take a moment to review the following guidelines.


## Reporting Issues

First off, we assume that you have read the [README](README.md) and the documentation pages in [`docs/src`](docs/src).

Before you report an issue, it is best to search for existing [issues](https://github.com/JuliaHealth/MedEye3d.jl/issues) that might help you. In case you have found a suitable issue and still need clarification, you can write your question in this issue.

If you then still feel the need to report an issue, we recommend the following:

- Open an [issue](https://github.com/JuliaHealth/MedEye3d.jl/issues/new).
- Provide as much context as you can about what you're running into.
- Provide project and platform versions, depending on what seems relevant. For a display problem, include the operating system, the GPU and the OpenGL version.

We will then take care of the issue as soon as possible.


## How to Contribute

- **Implement Code Changes**: Introduce your modifications, ensuring adherence to the [Julia Blue Style Guidelines](https://github.com/invenia/BlueStyle). For new features, include informative comments, docstrings, and consider enriching the documentation with relevant examples.

- **Validate Changes with Tests**: Execute existing tests (see [Running the Tests](#running-the-tests)) to verify the compatibility of your alterations with the current functionality. If applicable, incorporate additional tests to validate your new contributions: a new test file goes in `test/headless/` or `test/display/` and into the matching list in `test/runtests.jl`, and display tests use the helpers in `test/display/harness.jl`.

- **Undergo Code Review**: Open a pull request against `master`. Subject your code to review by maintainers, who will provide feedback and may request further adjustments before merging.

Formatting follows `.JuliaFormatter.toml` (Blue style). Format the files you change; do not reformat the whole code base in a pull request that changes behaviour.


## Running the Tests

CI runs the tests on Julia 1.11. MedEye3d.jl needs MedImages.jl 2.x. The General registry has MedImages 0.1.0 only, so take MedImages from its repository first. Loading a PET over a CT, `displayImage([(ct, "CT"), (pet, "PET")])`, calls SimpleITK through PyCall.jl, so the tests need a Python with `SimpleITK` and `numpy` (use `python3` below where that is the interpreter's name):

```bash
python -m pip install SimpleITK numpy
julia --project=. -e 'using Pkg; Pkg.develop(url="https://github.com/JuliaHealth/MedImages.jl")'
PYTHON=$(which python) julia --threads 4,1 --project=. -e 'using Pkg; Pkg.build("PyCall"); Pkg.test()'
```

`Pkg.build("PyCall")` is needed once, and again when the Python interpreter changes. `--threads 4,1` gives Julia one interactive thread, which the viewer requires. When PyCall cannot import SimpleITK, a local run warns and reports the three testsets that load a PET over a CT as skipped; with `CI=true` it fails.

The suite writes its own NIfTI volumes to a temporary directory (`test/synthetic_data.jl`): a 24 x 32 x 40 CT, a 12 x 16 x 20 PET and a 12 x 16 x 20 CT with doubled spacing. It reads no image file from the repository. It has two tiers:

- The headless tier (`test/headless/`) needs no window. It covers image loading, slicing, the quad and mouse geometry, the crosshair coordinates, the generated shader source, text layout, the keyboard shortcuts and the HDF5 helpers.
- The display tier (`test/display/`) opens the viewer in a 600 x 480 window, sends it the key, scroll and mouse messages that the GLFW callbacks send, and reads the frame back with `glReadPixels`. On macOS it asks for an OpenGL 4.1 core context; elsewhere it takes the context GLFW creates by default. The tier opens four windows on screen, one after the other, and takes about 20 s. The windows do not take the keyboard focus and the harness disconnects their input callbacks, so typing and moving the mouse during a run does not reach the viewer.

In December 2026, on an Apple M5 Pro, `Pkg.test()` ran 666 tests (510 headless, 156 display) in 60 s with every package already precompiled.

The environment variable `MEDEYE3D_TEST_DISPLAY` selects what the display tier does, for example `MEDEYE3D_TEST_DISPLAY=false julia --project=. -e 'using Pkg; Pkg.test()'`:

| Value | Effect |
| :--- | :--- |
| `auto` (default) | Run the display tier when Julia has exactly one interactive thread and GLFW can open a window with an OpenGL context. Otherwise log `Display tier SKIPPED` with the reason. |
| `true` | Run the display tier, and fail when one of the two conditions is not met. |
| `false` | Run the headless tier only. |

The Linux job in `.github/workflows/CI.yml` installs Xvfb and Mesa and runs the suite under `xvfb-run`. Take the package list and the command from there for a Linux machine without a display.

`test/runtests.jl` includes the files in `test/headless/` and `test/display/`. The `test_script*.jl` files, `test_spacing.jl`, `visualizationFromHdf5.jl` and `interactive.ipynb` in `test/` are interactive scripts with hard-coded data paths; the suite does not run them.

A test that fails must not be marked `@test_broken` or skipped to make the run green. Find out whether the code or the expectation is wrong and fix that one. The suite itself skips only when a display or SimpleITK is missing.


## License

By contributing to MedEye3d.jl, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).

Thank you for contributing to MedEye3d.jl! 🌟
