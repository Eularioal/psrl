"""Preserve a Science trajectory across generation migration boundaries."""

import re
from dataclasses import dataclass, field


@dataclass
class ScienceTrajectory:
    """Store portable tokens, tool progress, and checkpoint identity."""

    task: dict
    prompt: list[int]
    max_turn_tokens: int
    stage: int = 0
    turn_tokens: int = 0
    tokens: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)
    requests: int = 0
    migrations: int = 0

    @property
    def complete(self):
        return self.stage == 5

    async def advance(self, *, generate, tool, encode, decode, draining):
        """Finish or stop at a portable boundary without retaining a tool RPC waiter."""
        while not self.complete:
            if draining():
                self.migrations += 1
                return False
            if self.stage % 2 == 0:
                remaining = self.max_turn_tokens - self.turn_tokens
                if remaining <= 0:
                    raise RuntimeError("Science turn exceeded its generation budget.")
                if self.requests == self.stage // 2:
                    self.requests += 1
                output, finished = await generate(self.prompt + self.tokens, remaining)
                if len(output) > remaining:
                    raise RuntimeError("Generation exceeded the remaining token budget.")
                self.tokens.extend(output)
                self.mask.extend([1] * len(output))
                self.turn_tokens += len(output)
                if not finished and self.turn_tokens < self.max_turn_tokens:
                    self.migrations += 1
                    return False
                if self.stage == 0:
                    text = decode(self.tokens)
                    matches = re.findall(r"(?<![\d.])(?:0\.0003|0\.001|0\.003)(?![\d.])", text)
                    self.task["learning_rate"] = float(matches[-1]) if matches else 0.001
                self.turn_tokens = 0
                self.stage += 1
            else:
                mode = "train" if self.stage == 1 else "verify"
                result = await tool(self.task, mode)
                if result is None:
                    self.migrations += 1
                    return False
                self.tools.append(result)
                value = result["result"]
                outcome = (f"{value['updates']} optimizer updates" if mode == "train"
                           else f"score {value['reward']:.6f}")
                observation = encode(
                    f"\nTool {mode} result: {outcome}. "
                    + ("Explain the result before validation." if mode == "train" else "Summarize this score.")
                    + "\nAssistant:"
                )
                self.tokens.extend(observation)
                self.mask.extend([0] * len(observation))
                self.stage += 1
        return True
