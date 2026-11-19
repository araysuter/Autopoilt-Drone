# Native Stella bridge on Apple Silicon

Install Xcode or the Apple command-line tools and Micromamba 2.10, then run:

```bash
bash native/stella_bridge/build-macos-arm64.sh /path/to/isolated/build-directory
```

The script installs the locked native dependencies in the build directory, compiles and installs the pinned g2o and Stella sources there, and checks the vocabulary's SHA-256 digest. The local Stella CMake patch selects the imported target exported by the locked yaml-cpp package. Use the export commands printed at the end to configure the Python runner. Keep the build directory at its original location because the Mach-O load paths refer to its dependency prefix.

Set `MICROMAMBA` to a binary path when it is outside `PATH`. Set `CMAKE_BUILD_PARALLEL_LEVEL` to adjust the number of build jobs. The produced bridge targets macOS 15 or later.
