# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 (Baidu) model.

The CUDA implementation lives under `nvidia/` and is loaded through the model
registry. This package root stays import-light: request-path code imports
`hooks`, `parser` and `renderer` without loading torch model code.
"""
