"""cudaintosh: faster training of small PyTorch models on Apple Silicon Macs, with Metal kernels.

    import cudaintosh
    model = cudaintosh.optimize(model.to("mps"))
"""

from cudaintosh.kernels.adamw import AdamW
from cudaintosh.rewrite import Report, optimize, report

__version__ = "0.1.0"
__all__ = ["AdamW", "Report", "optimize", "report"]
