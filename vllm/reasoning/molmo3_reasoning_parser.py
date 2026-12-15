# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import Any

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.parser.molmo3 import _Molmo3GroundingStream, format_molmo3_grounding
from vllm.reasoning.identity_reasoning_parser import IdentityReasoningParser


class Molmo3ReasoningParser(IdentityReasoningParser):
    """Formats Molmo3 inline grounding tags in content without a thinking block."""

    engine_based_streaming: bool = True
    opens_reasoning_in_content: bool = True

    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._stream = _Molmo3GroundingStream()

    def extract_reasoning(self, model_output: str, request: Any) -> tuple[None, str]:
        return None, format_molmo3_grounding(model_output)

    def extract_reasoning_streaming(
        self, previous_text: str, current_text: str, delta_text: str, *_: Any, **__: Any
    ) -> DeltaMessage | None:
        return DeltaMessage(content=o) if (o := self._stream.feed(delta_text)) else None

    def finish_streaming(self) -> DeltaMessage | None:
        return DeltaMessage(content=o) if (o := self._stream.feed("", True)) else None
