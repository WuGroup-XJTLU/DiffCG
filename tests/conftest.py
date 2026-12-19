"""Unit tests run on CPU in float64 (design section 16). Set DIFFCG_TEST_X64=0 to keep float32."""

import os

import jax

if os.environ.get("DIFFCG_TEST_X64", "1") != "0":
    jax.config.update("jax_enable_x64", True)
