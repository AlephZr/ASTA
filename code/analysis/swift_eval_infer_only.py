#!/usr/bin/env python3
"""Run ms-swift VLMEvalKit generation without the benchmark review phase."""

from __future__ import annotations

import os
import sys
from typing import Any

from evalscope.run import run_task
from swift.llm.eval.eval import SwiftEval


class InferOnlySwiftEval(SwiftEval):
    def get_vlmeval_task_cfg(self, dataset: Any, url: str):
        task_cfg = super().get_vlmeval_task_cfg(dataset, url)
        task_cfg.eval_config["mode"] = "infer"
        resume_dir = os.environ.get("VLMEVAL_RESUME_DIR")
        if resume_dir:
            if not os.path.isdir(resume_dir):
                raise FileNotFoundError(
                    f"VLMEVAL_RESUME_DIR does not exist: {resume_dir}"
                )
            task_cfg.use_cache = os.path.abspath(resume_dir)
        return task_cfg

    def get_task_result(self, task_cfg):
        run_task(task_cfg=task_cfg)
        return {"mode": "infer", "datasets": list(self.args.eval_dataset)}


if __name__ == "__main__":
    InferOnlySwiftEval(sys.argv[1:]).main()
