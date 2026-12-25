# SPDX-License-Identifier: Apache-2.0
"""Local inputs shared by the Stage 1B entry points."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE1A_DIR = Path(os.environ.get("DORY2_STAGE1A_DIR", HERE.parent / "dory2_4b_stage1a")).resolve()
CORPORA = Path(os.environ.get("DORY2_CORPORA", STAGE1A_DIR / "cal_eval_corpora.json")).resolve()
SNAPSHOT = Path(os.environ["DORY2_SNAPSHOT"]).resolve() if "DORY2_SNAPSHOT" in os.environ else None
TEACHER_MODEL = os.environ.get("DORY2_TEACHER_MODEL", "")
