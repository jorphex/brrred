"""Single-sequence CPU generation for small synthetic Qwen4 GGUFs."""

import argparse
import copy
from dataclasses import dataclass
import json

import numpy as np

from src.core.gguf import check
from src.core.tokens import Tokenizer, sample
from src.models.qwen4.dflash import BLOCK, Draft
from src.models.qwen4.model import Model


@dataclass(frozen=True)
class Result:
    ids: tuple[int, ...]
    stop: str
    accepted: int
    proposed: int = 0


@dataclass
class State:
    buffers: dict[str, np.ndarray]
    history: list[int]
    rng: np.random.RandomState | None
    logits: np.ndarray | None = None
    finished: bool = False
    features: np.ndarray | None = None


class Session:
    """Snapshots share read-only weights. A successful operation publishes one new state."""

    def __init__(self, model, seed=None, *, drafter=None, depth=None):
        check(seed is None or (type(seed) is int and 0 <= seed < 2**32-1), "invalid seed")
        check(drafter is not None or depth is None, "depth requires a drafter")
        self.drafter = drafter
        self.depth = 6 if depth is None else depth
        self.model = model
        self.tokenizer = Tokenizer(model.meta)
        self.state = State(model.buffers(), [], None if seed is None else np.random.RandomState(seed))
        if drafter is not None:
            check(drafter.target is model, "drafter bound to another target")
            check(type(self.depth) is int and 0 < self.depth < BLOCK, "invalid draft depth")
            c = model.layout
            self.state.features = np.zeros((c.context, len(c.recurrent), c.width), "f4")

    def snapshot(self):
        branch = copy.copy(self)
        branch.state = copy.deepcopy(self.state)
        return branch

    def _consume(self, token):
        state = self.state
        row = None if state.features is None else state.features[len(state.history)]
        state.logits = self.model.step(token, state.history, state.buffers, features=row)["logits"]
        state.history.append(token)

    def prefill(self, ids):
        check(not self.state.finished and
              0 < len(ids) <= self.model.layout.context - len(self.state.history),
              "empty prompt, stopped session or context exhausted")
        branch = self.snapshot()
        for token in ids:
            branch._consume(token)
        self.state = branch.state

    def generate(self, budget, draft=None, cancelled=None):
        """Verify one supplied draft or run the attached drafter up to the output budget."""
        remaining = self.model.layout.context - len(self.state.history)
        check(self.state.logits is not None and not self.state.finished, "need an active prompt")
        check(type(budget) is int and 0 < budget <= remaining, "invalid budget or context exhausted")
        if draft is not None:
            check(self.drafter is None and 0 < len(draft) <= remaining and
                  all(type(t) is int and 0 <= t < self.model.layout.vocab for t in draft),
                  "invalid draft")
        branch = self.snapshot()
        start = len(branch.state.history)
        accepted = 0
        proposed = 0 if draft is None else len(draft)
        pending = ()
        reason = "limit"
        for index in range(budget):
            if cancelled and cancelled():
                raise InterruptedError("cancelled generation")
            # Draw once from the target even for a matching proposal. Rejected suffixes
            # never enter the committed convolution, delta, KV, history or RNG state.
            token = sample(branch.state.logits, branch.state.rng)
            if self.drafter is not None:
                if pending and pending[0] == token:
                    accepted += 1
                    pending = pending[1:]
                else:
                    # The first draw, a correction or a bonus anchors a fresh block.
                    # The draft sees only committed rows preceding that anchor.
                    pending = ()
                    count = min(self.depth, budget-index-1)
                    if count and token != self.tokenizer.eos:
                        prefix = branch.state.features[:len(branch.state.history)]
                        pending = self.drafter.propose(prefix, token, count)
                        proposed += count
            branch._consume(token)
            if draft is not None:
                if index == len(draft):
                    reason = "bonus"
                elif token != draft[index]:
                    reason = "correction"
                else:
                    accepted += 1
            if token == self.tokenizer.eos:
                branch.state.finished = True
                reason = "eos"
            if reason != "limit":
                break
        result = Result(tuple(branch.state.history[start:]), reason, accepted, proposed)
        self.state = branch.state
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture")
    parser.add_argument("prompt", help="already rendered text with optional control tokens")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, help="enable top-k 20, top-p 0.95, temperature 1")
    parser.add_argument("--drafter", help="paired synthetic DFlash2 GGUF")
    parser.add_argument("--depth", type=int, help="greedy draft length from 1 to 7 (default 6)")
    args = parser.parse_args()
    try:
        model = Model(args.fixture)
        drafter = Draft(args.drafter, model) if args.drafter else None
        session = Session(model, args.seed, drafter=drafter, depth=args.depth)
        ids = session.tokenizer.encode(args.prompt)
        session.prefill(ids)
        result = session.generate(args.tokens)
        report = dict(prompt=ids, output=result.ids, stop=result.stop,
                      bytes_hex=session.tokenizer.decode(result.ids).hex())
        if drafter is not None:
            report.update(proposed=result.proposed, accepted=result.accepted)
        print(json.dumps(report))
    except (ValueError, KeyError, OSError, FloatingPointError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
