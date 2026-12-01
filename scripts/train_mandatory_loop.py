"""Idea 3: four mandatory layers plus eight learned choices per token/loop.

One-based layer numbers in configuration. All 24 candidates still execute.
Reuse A's scorer, residual arithmetic, optimizer, trainer and diagnostics.
"""
from dataclasses import dataclass

import torch

from scripts.train_weighted_loop_ab import WeightedLoop, WeightedLoopConfig, weighted_topk


@dataclass
class MandatoryLoopConfig(WeightedLoopConfig):
    mandatory_layers: tuple[int, ...] = (1, 8, 13, 20)

    def __post_init__(self):
        super().__post_init__()
        layers = tuple(self.mandatory_layers)
        if not layers or any(type(i) is not int for i in layers):
            raise ValueError("mandatory_layers must be nonempty integer layer numbers")
        if len(set(layers)) != len(layers) or tuple(sorted(layers)) != layers:
            raise ValueError("mandatory_layers must be unique and sorted")
        if layers[0] < 1 or layers[-1] > self.n_layer:
            raise ValueError("mandatory_layers use one-based physical layer numbers")
        if not len(layers) < self.select_k < self.n_layer:
            raise ValueError("Require mandatory count < select_k < n_layer")
        if self.select_k - len(layers) < 2:
            raise ValueError("At least two optional choices are needed to learn softmax weights")
        if self.balance_alpha != 0.0:
            raise ValueError("Idea 3 screen has no balancing objective")
        self.mandatory_layers = layers


class MandatoryLoop(WeightedLoop):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__(config, pad_vocab_size_to)
        # Python indices survive meta -> to_empty without uninitialized buffers.
        self.mandatory_indices = tuple(i - 1 for i in config.mandatory_layers)
        self.optional_indices = tuple(i for i in range(config.n_layer)
                                      if i not in self.mandatory_indices)

    @staticmethod
    def validate_training_config(cfg):
        WeightedLoop.validate_training_config(cfg)
        if cfg["model"].get("balance_alpha") != 0.0:
            raise ValueError("Idea 3 requires balance_alpha=0")
        if tuple(cfg["model"].get("mandatory_layers", ())) != (1, 8, 13, 20):
            raise ValueError("Frozen Idea 3 screen uses mandatory_layers=[1,8,13,20]")
        if cfg["model"].get("window_pattern") != "SSSL" or cfg["model"].get("checkpoint_blocks") is not False:
            raise ValueError("Preserve SSSL windows and disabled activation recomputation")
        if cfg.get("world_size") != 2:
            raise ValueError("The paired production recipe requires two workers")

    def gates_from_scores(self, scores):
        # Exclude mandatory scores entirely: their coefficients cannot be shrunk.
        optional = torch.tensor(self.optional_indices, device=scores.device)
        mandatory = torch.tensor(self.mandatory_indices, device=scores.device)
        k = self.config.select_k - len(self.mandatory_indices)
        weights = weighted_topk(scores.index_select(-1, optional), k)
        gates = torch.zeros_like(scores, dtype=torch.float32).index_copy(-1, optional, weights)
        return gates.index_fill(-1, mandatory, 1.0)


def main():
    from scripts.train_loop_select import main as train
    train(model_class=MandatoryLoop, config_class=MandatoryLoopConfig)


if __name__ == "__main__":
    main()
