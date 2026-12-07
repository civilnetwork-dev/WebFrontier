# Third-party notices

WebFrontier is licensed under the Apache License 2.0 (`LICENSE`, `NOTICE`). It ports, bundles
or derives from the works below. Development-only tools (the transformers and gguf-py oracle
in `tools/oracle`, clang-format and clang-tidy in `tools/c-quality`) are not distributed.

## Colibri

https://github.com/JustVugg/colibri, Apache License 2.0, Copyright 2026 Vincenzo Fornaro.
`engines/colibri` and the shared `engines/core` port its engine to WebAssembly. Its license is
the same text as this repository's `LICENSE`; its notice is reproduced in `NOTICE`.

## Project Maya

https://github.com/mw00/project-maya. `engines/maya`, the shared `engines/core` and
`packages/sdk/src/gpu.ts` port its engine and expert tiering to WebAssembly and WebGPU.

```
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ggml quantisation codebooks

https://github.com/ggml-org/ggml. `engines/core/src/quant_tables.zig` holds ggml's i-quant
grids and value tables, generated from gguf-py by `tools/gen/iq_tables.py`.

```
MIT License

Copyright (c) 2023-2026 The ggml authors


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Public Sans

https://github.com/uswds/public-sans, SIL Open Font License 1.1, Copyright 2015 The Public Sans
Project Authors. The UI bundles it in `packages/ui/src/fonts`; the full license is
`packages/ui/src/fonts/OFL.txt`.
