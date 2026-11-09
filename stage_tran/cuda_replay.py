"""Capture a fixed-shape CUDA step so later frames replay the same kernels."""

import torch


def capture_cuda_graph(run):
    """Warm up ``run`` on a side stream, then record one replayable graph.

    ``run`` must read and write the same tensor storage on every call.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA graph capture requires a CUDA device")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph
