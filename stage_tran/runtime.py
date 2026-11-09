"""StageTran inference placement and application-level CPU thread policy."""
import torch

DEFAULT_CPU_THREADS = 1


def place_model(model, device):
    """Keep the window backbone on the inference device and small heads on CPU."""
    for name, module in model.named_children():
        module.to(device if name in ("input_proj", "gru", "head") else "cpu")
    return model


def add_runtime_arguments(parser, *, threads=DEFAULT_CPU_THREADS):
    parser.add_argument("--stage-tran-cpu-threads", type=int, default=threads,
                        help="Process-wide PyTorch CPU threads; 0 keeps current setting")


def configure_runtime(args, device=None):
    device = torch.device(args.device if device is None else device)
    if args.stage_tran_cpu_threads < 0:
        raise ValueError("--stage-tran-cpu-threads must be nonnegative")
    if args.stage_tran_cpu_threads:
        torch.set_num_threads(args.stage_tran_cpu_threads)
    print(f"[StageTran] network={device}, processing=cpu, "
          f"PyTorch CPU threads={torch.get_num_threads()} (process-wide)", flush=True)


def runtime_metadata(session):
    return {"stage_tran_network_device": str(session.stage.network_device),
            "stage_tran_processing_device": str(session.processing_device),
            "torch_cpu_threads": torch.get_num_threads()}
