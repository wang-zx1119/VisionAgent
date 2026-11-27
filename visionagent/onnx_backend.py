"""ONNX sessions for explicitly exported, input-compatible model variants."""
from types import SimpleNamespace

DEPTH_SIZE = {"fast": 392, "balanced": 518, "precise": 672}


def path_for(root, name, shape):
    height, width = shape
    return root / name / f"{name}-op17-{height}x{width}.onnx"


def session_for(path, provider="CPUExecutionProvider"):
    import onnxruntime as ort

    if provider not in ort.get_available_providers():
        raise ValueError(f"ONNX provider {provider} is unavailable.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=[provider])


class OrtForward:
    def __init__(self, session, depth):
        self.session = session
        self.depth = depth

    def __call__(self, pixel_values):
        import torch

        result = self.session.run(None, {"pixel_values": pixel_values.detach().cpu().numpy()})[0]
        value = torch.from_numpy(result)
        return SimpleNamespace(predicted_depth=value) if self.depth else value


def load(path, name, folder):
    if name == "depth-anything":
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
    else:
        from torchvision.models import MobileNet_V3_Small_Weights

        processor = MobileNet_V3_Small_Weights.DEFAULT.transforms()
    return OrtForward(session_for(path), name == "depth-anything"), processor
