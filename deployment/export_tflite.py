import json
import os
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from model import VectorNet


def fold_linear_bn(linear: torch.nn.Linear, bn: torch.nn.BatchNorm1d):
    """Fold BatchNorm1d statistics into Linear weight and bias for inference."""
    w = linear.weight.detach().cpu().numpy().astype(np.float32)
    b = linear.bias.detach().cpu().numpy().astype(np.float32)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)

    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = (w * scale[:, None]).astype(np.float32)
    b_folded = ((b - mean) * scale + beta).astype(np.float32)
    return w_folded, b_folded


def build_tflite_flatbuffer(model: VectorNet, tflite_path: str):
    """Build a float32 TFLite flatbuffer using ai_edge_litert."""
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.tools import flatbuffer_utils

    w1, b1 = fold_linear_bn(model.net[0], model.net[1])
    w2, b2 = fold_linear_bn(model.net[4], model.net[5])
    w3 = model.net[8].weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.net[8].bias.detach().cpu().numpy().astype(np.float32)

    model_t = schema.ModelT()
    model_t.version = 3
    model_t.description = "VectorNet"
    model_t.buffers = [schema.BufferT()]

    def add_buffer(arr=None):
        buf = schema.BufferT()
        if arr is not None:
            buf.data = np.ascontiguousarray(arr, dtype=np.float32).ravel().view(np.uint8)
        model_t.buffers.append(buf)
        return len(model_t.buffers) - 1

    tensors = []

    def add_tensor(name, shape, data=None):
        t = schema.TensorT()
        t.name = name
        t.shape = list(shape)
        t.type = schema.TensorType.FLOAT32
        t.buffer = add_buffer(data)
        tensors.append(t)
        return len(tensors) - 1

    t_in = add_tensor("input_mfcc", [1, w1.shape[1]])
    t_w1 = add_tensor("fc1_weight", w1.shape, w1)
    t_b1 = add_tensor("fc1_bias", b1.shape, b1)
    t_h1 = add_tensor("fc1_out", [1, w1.shape[0]])

    t_w2 = add_tensor("fc2_weight", w2.shape, w2)
    t_b2 = add_tensor("fc2_bias", b2.shape, b2)
    t_h2 = add_tensor("fc2_out", [1, w2.shape[0]])

    t_w3 = add_tensor("fc3_weight", w3.shape, w3)
    t_b3 = add_tensor("fc3_bias", b3.shape, b3)
    t_out = add_tensor("output_logits", [1, w3.shape[0]])

    op_code = schema.OperatorCodeT()
    op_code.deprecatedBuiltinCode = schema.BuiltinOperator.FULLY_CONNECTED
    op_code.builtinCode = schema.BuiltinOperator.FULLY_CONNECTED
    op_code.version = 1
    model_t.operatorCodes = [op_code]

    def make_fc(inputs, output, activation):
        op = schema.OperatorT()
        op.opcodeIndex = 0
        op.inputs = inputs
        op.outputs = [output]
        op.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
        opts = schema.FullyConnectedOptionsT()
        opts.fusedActivationFunction = activation
        op.builtinOptions = opts
        return op

    sg = schema.SubGraphT()
    sg.name = "main"
    sg.tensors = tensors
    sg.inputs = [t_in]
    sg.outputs = [t_out]
    sg.operators = [
        make_fc([t_in, t_w1, t_b1], t_h1, schema.ActivationFunctionType.RELU),
        make_fc([t_h1, t_w2, t_b2], t_h2, schema.ActivationFunctionType.RELU),
        make_fc([t_h2, t_w3, t_b3], t_out, schema.ActivationFunctionType.NONE),
    ]
    model_t.subgraphs = [sg]

    os.makedirs(os.path.dirname(tflite_path), exist_ok=True)
    flatbuffer_utils.write_model(model_t, tflite_path)


def export_tflite(model: VectorNet, sample_inputs: tuple, tflite_path: str):
    try:
        import litert_torch

        edge_model = litert_torch.convert(model, sample_inputs)
        edge_model.export(tflite_path)
    except ImportError:
        build_tflite_flatbuffer(model, tflite_path)


def verify_tflite(tflite_path: str, sample_input: torch.Tensor, torch_out: np.ndarray):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(in_idx, sample_input.numpy())
    interpreter.invoke()
    tflite_out = interpreter.get_tensor(out_idx)

    max_diff = float(np.max(np.abs(torch_out - tflite_out)))
    print(f"PyTorch: {np.round(torch_out[0], 5)}")
    print(f"TFLite : {np.round(tflite_out[0], 5)}")
    print(f"Max abs diff: {max_diff:.2e}")
    assert np.allclose(torch_out, tflite_out, atol=1e-5), f"Parity check failed (diff={max_diff})"
    return tflite_out


def write_c_header(
    tflite_path: str,
    header_path: str,
    scaler_mean: list,
    scaler_scale: list,
    species_names: list,
    ref_raw_input: np.ndarray,
    ref_logits: np.ndarray,
):
    with open(tflite_path, "rb") as f:
        data = f.read()

    magic = data[4:8].decode("ascii", errors="replace")
    assert magic == "TFL3", f"Unexpected flatbuffer magic: {magic!r}"

    os.makedirs(os.path.dirname(os.path.abspath(header_path)), exist_ok=True)
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("#ifndef MODEL_H\n#define MODEL_H\n\n")
        f.write("alignas(16) const unsigned char model_data[] = {\n")
        for i in range(0, len(data), 12):
            chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 12])
            f.write(f"  {chunk},\n")
        f.write("};\n")
        f.write(f"const unsigned int model_data_len = {len(data)};\n\n")

        f.write(f"constexpr int kNumFeatures = {len(scaler_mean)};\n")
        f.write(f"constexpr int kNumClasses = {len(species_names)};\n\n")
        f.write("const char* const SPECIES_NAMES[kNumClasses] = {\n")
        for name in species_names:
            f.write(f'  "{name}",\n')
        f.write("};\n\n")

        f.write("const float SCALER_MEAN[kNumFeatures] = {\n  ")
        f.write(", ".join(f"{val:.6f}f" for val in scaler_mean))
        f.write("\n};\n\n")

        f.write("const float SCALER_SCALE[kNumFeatures] = {\n  ")
        f.write(", ".join(f"{val:.6f}f" for val in scaler_scale))
        f.write("\n};\n\n")

        f.write("const float REF_RAW_INPUT[kNumFeatures] = {\n  ")
        f.write(", ".join(f"{float(val):.6f}f" for val in ref_raw_input))
        f.write("\n};\n\n")

        f.write("const float REF_EXPECTED_LOGITS[kNumClasses] = {\n  ")
        f.write(", ".join(f"{float(val):.6f}f" for val in ref_logits))
        f.write("\n};\n\n")

        f.write("#endif  // MODEL_H\n")

    print(f"Wrote {header_path} ({len(data):,} bytes)")


def main():
    ckpt_path = os.path.join(PROJECT_ROOT, "models", "baseline_model.pth")
    scaler_path = os.path.join(PROJECT_ROOT, "models", "scaler_params.json")
    label_map_path = os.path.join(PROJECT_ROOT, "models", "label_map.json")
    features_path = os.path.join(PROJECT_ROOT, "data", "processed", "features.npz")

    tflite_path = os.path.join(PROJECT_ROOT, "models", "model.tflite")
    header_path = os.path.join(
        PROJECT_ROOT, "firmware", "arduino", "esp32_insect_classifier", "model.h"
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    in_features = ckpt.get("in_features", 48)
    num_classes = ckpt.get("num_classes", 6)

    model = VectorNet(in_features=in_features, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    scaler_mean = np.array(scaler["mean"], dtype=np.float32)
    scaler_scale = np.array(scaler["scale"], dtype=np.float32)

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    species_names = [label_map[str(i)] for i in range(num_classes)]

    dataset = np.load(features_path, allow_pickle=True)
    ref_raw = dataset["X"][0].astype(np.float32)
    ref_norm = (ref_raw - scaler_mean) / scaler_scale
    sample_input = torch.tensor(ref_norm, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        torch_out = model(sample_input).numpy()

    export_tflite(model, (sample_input,), tflite_path)
    tflite_out = verify_tflite(tflite_path, sample_input, torch_out)

    write_c_header(
        tflite_path=tflite_path,
        header_path=header_path,
        scaler_mean=scaler_mean.tolist(),
        scaler_scale=scaler_scale.tolist(),
        species_names=species_names,
        ref_raw_input=ref_raw,
        ref_logits=tflite_out[0],
    )


if __name__ == "__main__":
    main()
