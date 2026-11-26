"""
compilation_reward.py

Compilation reward for CodeAlchemist.

Checks whether generated Python code is syntactically valid.

Returns:
    1.0 -> code compiles successfully
    0.0 -> syntax/compilation failure
"""

from __future__ import annotations

import py_compile
import tempfile
from pathlib import Path

from configs.reward_config import REWARD_CONFIG


def compilation_reward(
    code: str,
    timeout: int | None = None
) -> float:
    """
    Check whether generated Python code compiles.

    This function checks syntax only.

    It does NOT execute the program because
    competitive-programming solutions normally
    require input from stdin.
    """

    if not code or not code.strip():

        return REWARD_CONFIG.COMPILATION_FAILURE_REWARD

    temp_file = None

    try:

        # --------------------------------------------------
        # Create temporary Python file
        # --------------------------------------------------

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write(code)

            temp_file = Path(f.name)

        # --------------------------------------------------
        # Compile only
        # --------------------------------------------------

        py_compile.compile(
            str(temp_file),
            doraise=True
        )

        return (
            REWARD_CONFIG.COMPILATION_SUCCESS_REWARD
        )

    except (
        SyntaxError,
        py_compile.PyCompileError
    ):

        return (
            REWARD_CONFIG.COMPILATION_FAILURE_REWARD
        )

    except Exception:

        return (
            REWARD_CONFIG.COMPILATION_FAILURE_REWARD
        )

    finally:

        if temp_file is not None:

            try:
                temp_file.unlink(
                    missing_ok=True
                )

            except Exception:
                pass

        # py_compile may create a __pycache__
        # directory next to the temporary file.
        if temp_file is not None:

            cache_dir = temp_file.parent / "__pycache__"

            if cache_dir.exists():

                try:

                    for file in cache_dir.iterdir():

                        file.unlink(
                            missing_ok=True
                        )

                    cache_dir.rmdir()

                except Exception:
                    pass