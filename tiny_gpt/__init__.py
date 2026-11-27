"""tiny_gpt: a small GPT in NumPy with hand-written backprop, trained on a CPU."""

__version__ = "0.1.0"

from .checkpoint import load_model, save_model
from .data import Dataset, format_sum, make_dataset, parse_answer
from .flops import count_params, flops_per_token, measure_matmul_rate, speed_report
from .gradcheck import check_layer, check_model
from .model import GPT, GPTConfig
from .optim import AdamW, clip_grad_norm, cosine_lr
from .train import TrainConfig, evaluate_loss, exact_match_accuracy, train

__all__ = [
    "__version__", "GPT", "GPTConfig", "AdamW", "clip_grad_norm", "cosine_lr",
    "Dataset", "make_dataset", "format_sum", "parse_answer",
    "TrainConfig", "train", "evaluate_loss", "exact_match_accuracy",
    "count_params", "flops_per_token", "measure_matmul_rate", "speed_report",
    "check_layer", "check_model", "save_model", "load_model",
]
