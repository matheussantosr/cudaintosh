"""cudintosh: faster training of small PyTorch models on Apple Silicon Macs, with Metal kernels.

    import cudintosh
    model = cudintosh.optimize(model.to("mps"))
"""

from cudintosh.rewrite import Report, optimize, report

__version__ = "0.1.0"
__all__ = ["Report", "optimize", "report"]
