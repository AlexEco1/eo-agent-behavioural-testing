# server

The model server is llama.cpp's own server (`llama-server`) of release b12465, commit
`9214bdb554544c35e4a9e2c2e8b75d8cfee330ab`. `configs/backend.yaml` holds its command line and what
differs per model, and `scripts/run_agents.sh` starts it.

GLM-4.7-Flash and Muse Glimmer are served from a copy of the release folder in which exactly one file
differs: `libllama-common.so.1.0.0`, built from the source of the same release plus the patch in this
folder. Every other model is served from the release as it is.

| File | Content |
|---|---|
| `union_args.diff` | the patch against the source of release b12465 (SHA-256 `d5c7ac80506e5e1781933a918d55b580dcaaa4ee1430f23ba396ee29fb32d2f2`) |
| `args_check.py` | a check of stored transcripts: did every argument of every tool call arrive in a type its declaration allows |

## What the patch changes

The patch changes two source files: `common/chat-auto-parser-generator.cpp` (the reader of the tool
calls of GLM-4.7-Flash) and `common/parsers/muse-glimmer.cpp`.

The release reads the value of a tool parameter as raw text whenever the parameter may be a string,
and as JSON only when it cannot be a string. So a parameter without a declared type receives plain
text only, and a parameter declared as "string or list" or "number, string or list" receives a list
or a number as text.

With the patch, for a parameter without a declared type and for one declared as a string or other
types, the value is first read as JSON of the other types the declaration allows (object, list,
number, true or false, null) and as text when none fits. A parameter declared as a string only, and
a parameter that cannot be a string, are read as in the release. The grammar that constrains what
the model may write is the release's raw-text rule for these parameters, unchanged.

One edge: a text that is only a number, `true`, `false` or `null` arrives as that value when the
declaration allows that type.

## How the library is built

1. Take the source archive of the release, tag `b12465` of `github.com/ggml-org/llama.cpp`
   (`llama.cpp-b12465-source.tar.gz`, SHA-256
   `adb194664fb13cea5f23f92039368dad481575733fd1e4c7201b2772a0d665b1`), and unpack it.
2. Apply the patch in the source folder: `patch -p0 < union_args.diff`.
3. Build only the target `llama-common`, with the options of the release's own build. CUDA is left
   out, because this library holds no CUDA code:

   ```
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
     -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=OFF \
     -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
     -DGGML_RPC=ON -DLLAMA_CONNECT=ON
   cmake --build build --target llama-common
   ```

   Where the OpenSSL headers are not installed system-wide, `-DOPENSSL_INCLUDE_DIR`,
   `-DOPENSSL_SSL_LIBRARY` and `-DOPENSSL_CRYPTO_LIBRARY` name them. The library of the runs was
   built with GCC 13.3.0, cmake 4.4.5, ninja and the OpenSSL headers 3.0.13.
4. Copy the release folder, and replace `libllama-common.so.1.0.0` in the copy by the file built.
   Name the copy in `configs/backend.yaml` (`patched.folder`).

## How it is checked

- The checksums. The release's `libllama-common.so.1.0.0` has the SHA-256
  `5604eb6a0bccb5ab59f634aed61a71cd4ab6af738bc34635f725527e8ee75c85`, the file of the runs has
  `6f5badd3740882954e8b08c5c47f16bae7494544aee30f7b057f8df61ea31362`. Both are in
  `configs/backend.yaml`. A build with another compiler or other library versions can give a file
  with another checksum: then `patched.library.sha256` has to name the file that was built.
- The server reports the build `b12465-9214bdb55` from both folders. So after every start
  `scripts/run_agents.sh` compares the checksum of the library file the server process has loaded
  with the one expected for the model, and the agent loop writes the file's name and SHA-256 into
  each transcript of the two models (`--server-library`, see `loop/README.md`).
- The arguments of stored runs:

  ```
  python server/args_check.py <transcript folder> ...
  ```

  For every tool call of every run in the folders, each argument is compared with the parameter's
  declaration in the tool's schema, which the script lists from the three tool servers
  (`adapters/<benchmark>/server.py`). Per folder it prints the number of values of a type the
  declaration does not allow, the number of texts that hold JSON of another type the declaration
  allows (a list written into "text or list" that arrived as text), and the number of arguments
  the tool does not have. `--schemas <file.json>` keeps the listed declarations in a file and reads
  them from there the next time. Listing them starts the tool servers of all three benchmarks, so
  the check needs the downloads and the started tool servers of all three, also when the folders
  to check hold runs of one benchmark (`python adapters/fetch_data.py`, then
  `python adapters/<benchmark>/server.py < /dev/null` once for each, see the root `README.md`),
  unless the declarations are read from a file of `--schemas` that exists. A tool server that does
  not start stops the check with a message that names its benchmark and the commands that prepare
  it.
  Without a folder it prints its usage and does nothing else.
