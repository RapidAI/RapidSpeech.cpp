#!/usr/bin/env python3
"""Extract the deployed X-ASR weights from the official ONNX release into an
icefall-named state dict (saved as .npz).

Why: streaming_exp/pretrained.pt on HF is a DIFFERENT (older, pre-punctuation)
checkpoint than the deployed ONNX models — token ids shift by 13 and
predictions differ.  The ONNX trio is the model that matches the released
tokens.txt, so we recover every parameter from the ONNX graphs.

Run with a python that has the `onnx` package (e.g. /tmp/onnxenv/bin/python3):
    python3 extract_onnx_weights.py --model-dir /Volumes/z5_picture/resource/X-ASR \
        --output /Volumes/z5_picture/resource/X-ASR/deployed_weights.npz

Recovered keys (icefall names):
    encoder_embed.*                        (named in ONNX)
    encoder.encoders.{s}.layers.{l}.*      biases/conv/norm named; linear
                                           weights recovered from anonymous
                                           MatMul constants (transposed back)
    encoder.encoders.{s}.layers.{l}.self_attn_weights.linear_pos.weight
                                           assigned by /linear_pos_N/ scope order
    ....depthwise_conv.chunkwise_conv_scale  [2,C,k] reassembled from the two
                                           folded Slice constants (left, right)
    encoder.encoders.{s}.downsample.softmax_weight   (ds,) — softmax(bias) folded
    encoder.downsample_output.softmax_weight
    joiner.encoder_proj.{weight,bias}      (from encoder ONNX)
    decoder.embedding.weight, decoder.conv.weight, joiner.decoder_proj.{weight,bias}
                                           (from decoder ONNX)
    joiner.output_linear.{weight,bias}     (from joiner ONNX)
"""
import argparse
import collections
import re

import numpy as np
import onnx
from onnx import numpy_helper


def build_maps(graph):
    init = {t.name: t for t in graph.initializer}
    producer = {}
    consumers = collections.defaultdict(list)
    for idx, n in enumerate(graph.node):
        for o in n.output:
            producer[o] = (idx, n)
        for i in n.input:
            consumers[i].append((idx, n))
    return init, producer, consumers


def to_np(t):
    return numpy_helper.to_array(t).copy()


def anchored_linear_weights(graph, init, producer, consumers, bias_suffix=".bias"):
    """For every named initializer `M.bias` consumed by Add/Gemm whose matmul
    weight is anonymous, return {M.weight: np array [out, in]}."""
    out = {}
    for name, t in init.items():
        if name.startswith("onnx::") or not name.endswith(bias_suffix):
            continue
        module = name[: -len(bias_suffix)]
        for idx, n in consumers[name]:
            if n.op_type == "Add":
                other = [i for i in n.input if i != name]
                if len(other) != 1 or other[0] not in producer:
                    continue
                _, prod = producer[other[0]]
                if prod.op_type != "MatMul":
                    continue
                wname = prod.input[1]
                if wname in init and wname.startswith("onnx::"):
                    w = to_np(init[wname])  # [in, out] (transposed for MatMul)
                    out[module + ".weight"] = np.ascontiguousarray(w.T)
            elif n.op_type == "Gemm":
                # Gemm(A, B, C): C = bias, B = weight (check transB)
                if n.input[2] != name:
                    continue
                wname = n.input[1]
                transB = 0
                for a in n.attribute:
                    if a.name == "transB":
                        transB = a.i
                if wname in init and wname.startswith("onnx::"):
                    w = to_np(init[wname])
                    out[module + ".weight"] = np.ascontiguousarray(w if transB else w.T)
    return out


def scope_of(node_name):
    """'/encoder/encoders.0/.../linear_pos_3/MatMul' -> 'linear_pos_3'
    (torch traces use flat scopes like /linear_pos_3/MatMul)."""
    parts = node_name.strip("/").split("/")
    return parts[-2] if len(parts) >= 2 else ""


def scope_index(scope, base):
    if scope == base:
        return 0
    m = re.fullmatch(re.escape(base) + r"_(\d+)", scope)
    return int(m.group(1)) if m else None


def layer_enumeration(cfg_layers):
    """[(stack, layer)] in execution order."""
    out = []
    for s, nl in enumerate(cfg_layers):
        for l in range(nl):
            out.append((s, l))
    return out


def extract_encoder(path, sd):
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    init, producer, consumers = build_maps(g)

    # 1. named initializers pass through (params exported with their names)
    for name, t in init.items():
        if not name.startswith("onnx::"):
            sd[name] = to_np(t)

    # 2. linear weights anchored by named biases
    sd.update(anchored_linear_weights(g, init, producer, consumers))

    # config needed for scope-order assignment
    meta = {p.key: p.value for p in m.metadata_props}
    num_layers = [int(x) for x in meta["num_encoder_layers"].split(",")]
    layers = layer_enumeration(num_layers)

    # 3. linear_pos: nodes /linear_pos_N/MatMul in module-scope order == layer order
    lp = {}
    for idx, n in enumerate(g.node):
        if n.op_type != "MatMul":
            continue
        k = scope_index(scope_of(n.name if n.name else ""), "linear_pos")
        if k is None:
            # fall back to output name scope
            k = scope_index(scope_of(n.output[0]), "linear_pos")
        if k is None:
            continue
        wname = n.input[1]
        assert wname in init, wname
        lp[k] = to_np(init[wname]).T  # [out, pos_dim]
    assert len(lp) == len(layers), (len(lp), len(layers))
    def layer_prefix(s, l):
        # wrapped stacks (ds>1) nest under ".encoder."
        for p in (
            f"encoder.encoders.{s}.layers.{l}.",
            f"encoder.encoders.{s}.encoder.layers.{l}.",
        ):
            if p + "norm.bias" in sd:
                return p
        raise RuntimeError(f"no prefix for stack {s} layer {l}")

    for k, (s, l) in enumerate(layers):
        sd[layer_prefix(s, l) + "self_attn_weights.linear_pos.weight"] = (
            np.ascontiguousarray(lp[k])
        )

    # 4. chunkwise_conv_scale: two folded [C, k] Slice constants per conv module.
    #    Identify each conv module by its named chunkwise_conv.weight consumer
    #    node index, then take the two nearest (C,k) anon Slice constants by
    #    node order (left first, right second — matches _get_chunk_scale).
    conv_modules = []  # (node_idx, module_prefix, C, k)
    for name in init:
        mm = re.fullmatch(
            r"(encoder\.encoders\.\d+\.(?:encoder\.)?layers\.\d+\.conv_module\d)\.depthwise_conv\.chunkwise_conv\.weight",
            name,
        )
        if not mm:
            continue
        w = init[name]
        C, k = w.dims[0], w.dims[2]
        cons = [idx for idx, n in consumers[name] if n.op_type == "Conv"]
        assert cons, name
        conv_modules.append((cons[0], mm.group(1), C, k))
    conv_modules.sort()

    # anon (C,k) consts consumed by Slice nodes, in node order
    edge_consts = []  # (consumer_idx, name, C, k)
    for name, t in init.items():
        if not name.startswith("onnx::") or len(t.dims) != 2:
            continue
        C, k = t.dims
        if (C, k) not in {(cm[2], cm[3]) for cm in conv_modules}:
            continue
        cons = consumers[name]
        if len(cons) == 1 and cons[0][1].op_type == "Slice":
            edge_consts.append((cons[0][0], name, C, k))
    edge_consts.sort()
    assert len(edge_consts) == 2 * len(conv_modules), (
        len(edge_consts),
        len(conv_modules),
    )
    # pair edges to modules by interleaving order: for each module (sorted by
    # conv node idx) the two preceding-or-nearby Slice consts belong to it.
    # Edge Slices execute just before the chunkwise Conv, in graph order.
    ei = 0
    for conv_idx, prefix, C, k in conv_modules:
        left_name, right_name = edge_consts[ei][1], edge_consts[ei + 1][1]
        assert edge_consts[ei][2:] == (C, k) and edge_consts[ei + 1][2:] == (C, k), (
            prefix,
            edge_consts[ei],
        )
        ei += 2
        left = to_np(init[left_name])
        right = to_np(init[right_name])
        sd[f"{prefix}.depthwise_conv.chunkwise_conv_scale"] = np.stack(
            [left, right]
        ).astype(np.float32)

    # 5. downsample softmax weights: (ds,1,1) anon consts consumed by Mul in
    #    /downsample*/ scope; scope index -> stacks with ds>1 in order, then
    #    downsample_output.
    ds_stacks = []  # module names in execution order
    meta_ds = None
    # derive stack downsampling from cached conv state shapes? simpler: from
    # known layout — stacks with ds != 1 are those whose scope appears.
    ds_nodes = []
    out_ds_node = None
    for idx, n in enumerate(g.node):
        if n.op_type != "Mul":
            continue
        sc = scope_of(n.name if n.name else n.output[0])
        anon = [i for i in n.input if i in init and i.startswith("onnx::")]
        if not anon:
            continue
        if sc == "downsample_output":
            out_ds_node = (idx, anon[0])
            continue
        k = scope_index(sc, "downsample")
        if k is None:
            continue
        ds_nodes.append((idx, k, anon[0]))
    ds_nodes.sort()
    # execution order: encoders.1..encoders.5 (ds>1), then downsample_output
    ds_stacks = [1, 2, 3, 4, 5]
    assert len(ds_nodes) == len(ds_stacks), len(ds_nodes)
    assert out_ds_node is not None
    for (idx, k, wname), s in zip(ds_nodes, ds_stacks):
        sd[f"encoder.encoders.{s}.downsample.softmax_weight"] = to_np(
            init[wname]
        ).reshape(-1)
    sd["encoder.downsample_output.softmax_weight"] = to_np(
        init[out_ds_node[1]]
    ).reshape(-1)

    return meta


def extract_decoder(path, sd):
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    init, producer, consumers = build_maps(g)
    for name, t in init.items():
        if not name.startswith("onnx::"):
            sd.setdefault(name, to_np(t))
    sd.update(anchored_linear_weights(g, init, producer, consumers))
    # embedding: Gather(weight, y)
    for idx, n in enumerate(g.node):
        if n.op_type == "Gather" and n.input[0] in init:
            sd["decoder.embedding.weight"] = to_np(init[n.input[0]])
        if n.op_type == "Conv" and n.input[1] in init:
            sd["decoder.conv.weight"] = to_np(init[n.input[1]])


def extract_joiner(path, sd):
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    init, producer, consumers = build_maps(g)
    for name, t in init.items():
        if not name.startswith("onnx::"):
            sd.setdefault(name, to_np(t))
    sd.update(anchored_linear_weights(g, init, producer, consumers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/Volumes/z5_picture/resource/X-ASR")
    ap.add_argument("--output", default=None)
    ap.add_argument("--suffix", default="160ms")
    args = ap.parse_args()
    out_path = args.output or f"{args.model_dir}/deployed_weights"

    sd = {}
    meta = extract_encoder(f"{args.model_dir}/encoder-{args.suffix}.onnx", sd)
    extract_decoder(f"{args.model_dir}/decoder-{args.suffix}.onnx", sd)
    extract_joiner(f"{args.model_dir}/joiner-{args.suffix}.onnx", sd)

    # normalize key names: strip any leading "encoder."/"decoder."/"joiner."
    # scoping quirks are handled above; report what we have
    n_named = sum(1 for k in sd if not k.startswith("onnx::"))
    print(f"extracted {len(sd)} tensors")
    groups = collections.Counter(k.split(".")[0] for k in sd)
    print(dict(groups))
    # write individual .npy files (a directory) — avoids npz zip/CRC issues
    # across numpy versions; tensor names contain '.', so encode '/'->'%'.
    import os
    os.makedirs(out_path, exist_ok=True)
    for k, v in sd.items():
        np.save(os.path.join(out_path, k + ".npy"), np.ascontiguousarray(v.astype(np.float32) if v.dtype != np.int64 else v))
    print("saved dir:", out_path)


if __name__ == "__main__":
    main()
