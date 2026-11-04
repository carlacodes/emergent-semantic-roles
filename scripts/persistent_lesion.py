"""Persistent lesion: zeroed neurons stay at zero during fine-tuning.

The paper's claim ("necessary for *learning* semantic roles") requires that
the lesioned neurons cannot relearn during training. This module provides:

1. **Gradient masking**: zero out gradients on the lesioned weight rows/cols
   so AdamW never updates them.
2. **Output hook**: set the GELU outputs to zero at every forward pass, which
   is belt-and-braces since the weights are also zeroed.
3. **Assertion**: verify that the lesion holds after training.

The flag `persistent=True` (default) keeps the zeros in place. Setting
`persistent=False` allows the old relearn behaviour for comparison.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def install_persistent_lesion(
    model: nn.Module,
    groups: Dict[int, List[int]],
    family: str = "custom",
    persistent: bool = True,
) -> List:
    """Install a persistent lesion on the specified FFN neurons.

    Parameters
    ----------
    model : nn.Module
        The model to lesion.
    groups : dict
        Maps layer index to list of neuron indices to zero.
    family : str
        Model family: "custom", "gpt2", or "pythia".
    persistent : bool
        If True, keep the zeros in place via gradient masking and output hooks.
        If False, just zero once (the old relearn behaviour).

    Returns
    -------
    list
        List of hook handles (empty if persistent=False).
    """
    handles = []

    for layer, indices in groups.items():
        if not indices:
            continue
        idx_t = torch.as_tensor(sorted(indices), dtype=torch.long)

        if family == "custom":
            fc_in = model.blocks[layer].ffn.linear1
            fc_out = model.blocks[layer].ffn.linear2
            activation = model.blocks[layer].ffn.activation
            w_in_axis = 0
            w_out_axis = 1
        elif family == "gpt2":
            mlp = model.h[layer].mlp
            fc_in = mlp.c_fc
            fc_out = mlp.c_proj
            activation = mlp.act
            w_in_axis = 1
            w_out_axis = 0
        elif family == "pythia":
            mlp = model.layers[layer].mlp
            fc_in = mlp.dense_h_to_4h
            fc_out = mlp.dense_4h_to_h
            activation = mlp.act
            w_in_axis = 0
            w_out_axis = 1
        else:
            raise ValueError(f"Unknown family: {family}")

        dev = fc_in.weight.device
        i = idx_t.to(dev)

        with torch.no_grad():
            if w_in_axis == 0:
                fc_in.weight[i, :] = 0
            else:
                fc_in.weight[:, i] = 0
            fc_in.bias[i] = 0

            if w_out_axis == 1:
                fc_out.weight[:, i] = 0
            else:
                fc_out.weight[i, :] = 0

        if not persistent:
            continue

        m_in_w = torch.ones_like(fc_in.weight)
        if w_in_axis == 0:
            m_in_w[i, :] = 0
        else:
            m_in_w[:, i] = 0
        m_in_b = torch.ones_like(fc_in.bias)
        m_in_b[i] = 0

        m_out_w = torch.ones_like(fc_out.weight)
        if w_out_axis == 1:
            m_out_w[:, i] = 0
        else:
            m_out_w[i, :] = 0

        def make_grad_hook(mask):
            def hook(grad):
                return grad * mask
            return hook

        handles.append(fc_in.weight.register_hook(make_grad_hook(m_in_w)))
        handles.append(fc_in.bias.register_hook(make_grad_hook(m_in_b)))
        handles.append(fc_out.weight.register_hook(make_grad_hook(m_out_w)))

        def make_output_hook(idx):
            def hook(module, inputs, output):
                out = output.clone()
                out[..., idx.to(output.device)] = 0
                return out
            return hook

        handles.append(activation.register_forward_hook(make_output_hook(i)))

    return handles


def assert_lesion_holds(
    model: nn.Module,
    groups: Dict[int, List[int]],
    family: str = "custom",
) -> None:
    """Assert that the lesioned neurons have zero weights.

    Raises
    ------
    AssertionError
        If any lesioned weight is non-zero.
    """
    for layer, indices in groups.items():
        if not indices:
            continue
        idx_t = torch.as_tensor(sorted(indices), dtype=torch.long)

        if family == "custom":
            fc_in = model.blocks[layer].ffn.linear1
            fc_out = model.blocks[layer].ffn.linear2
            w_in_axis = 0
            w_out_axis = 1
        elif family == "gpt2":
            mlp = model.h[layer].mlp
            fc_in = mlp.c_fc
            fc_out = mlp.c_proj
            w_in_axis = 1
            w_out_axis = 0
        elif family == "pythia":
            mlp = model.layers[layer].mlp
            fc_in = mlp.dense_h_to_4h
            fc_out = mlp.dense_4h_to_h
            w_in_axis = 0
            w_out_axis = 1
        else:
            raise ValueError(f"Unknown family: {family}")

        dev = fc_in.weight.device
        i = idx_t.to(dev)

        with torch.no_grad():
            if w_in_axis == 0:
                in_w_sum = fc_in.weight[i, :].abs().sum().item()
            else:
                in_w_sum = fc_in.weight[:, i].abs().sum().item()
            in_b_sum = fc_in.bias[i].abs().sum().item()

            if w_out_axis == 1:
                out_w_sum = fc_out.weight[:, i].abs().sum().item()
            else:
                out_w_sum = fc_out.weight[i, :].abs().sum().item()

        total = in_w_sum + in_b_sum + out_w_sum
        assert total == 0.0, (
            f"Layer {layer} lesion leaked: in_w={in_w_sum}, in_b={in_b_sum}, "
            f"out_w={out_w_sum}"
        )


def assert_activations_zero(
    model: nn.Module,
    sample_batch: Dict[str, torch.Tensor],
    groups: Dict[int, List[int]],
    family: str = "custom",
    device: torch.device = None,
) -> None:
    """Assert that the lesioned neuron activations are zero on a sample batch.

    Parameters
    ----------
    model : nn.Module
        The lesioned model.
    sample_batch : dict
        A batch with input_ids and attention_mask.
    groups : dict
        Maps layer index to list of neuron indices.
    family : str
        Model family.
    device : torch.device
        Device to run on.

    Raises
    ------
    AssertionError
        If any lesioned neuron has non-zero activation.
    """
    if device is None:
        device = next(model.parameters()).device

    captured = {}
    handles = []

    for layer, indices in groups.items():
        if not indices:
            continue
        idx_t = torch.as_tensor(sorted(indices), dtype=torch.long)

        if family == "custom":
            activation = model.blocks[layer].ffn.activation
        elif family == "gpt2":
            activation = model.h[layer].mlp.act
        elif family == "pythia":
            activation = model.layers[layer].mlp.act
        else:
            raise ValueError(f"Unknown family: {family}")

        def make_capture(layer_idx, idx):
            def hook(module, inputs, output):
                vals = output[..., idx.to(output.device)]
                captured[layer_idx] = vals.detach().abs().max().item()
            return hook

        handles.append(activation.register_forward_hook(make_capture(layer, idx_t)))

    model.eval()
    with torch.no_grad():
        ids = sample_batch["input_ids"].to(device)
        mask = sample_batch["attention_mask"].to(device)
        if family == "custom":
            model(ids, mask)
        else:
            model(input_ids=ids, attention_mask=mask)

    for handle in handles:
        handle.remove()

    for layer, max_val in captured.items():
        assert max_val == 0.0, f"Layer {layer} activation leak: max abs = {max_val}"


def remove_lesion_hooks(handles: List) -> None:
    """Remove all lesion hooks."""
    for handle in handles:
        handle.remove()


def get_ffn_width_per_layer(model: nn.Module, family: str, n_layers: int) -> Dict[int, int]:
    """Get the FFN intermediate dimension for each layer.

    Parameters
    ----------
    model : nn.Module
        The model.
    family : str
        Model family.
    n_layers : int
        Number of layers.

    Returns
    -------
    dict
        Maps layer index to FFN intermediate dimension.
    """
    widths = {}
    for layer in range(n_layers):
        if family == "custom":
            widths[layer] = model.blocks[layer].ffn.linear1.out_features
        elif family == "gpt2":
            widths[layer] = model.h[layer].mlp.c_fc.weight.shape[1]
        elif family == "pythia":
            widths[layer] = model.layers[layer].mlp.dense_h_to_4h.out_features
        else:
            raise ValueError(f"Unknown family: {family}")
    return widths


def activation_module(model: nn.Module, family: str, layer: int) -> nn.Module:
    """The FFN activation whose outputs are the lesioned neurons."""
    if family == "custom":
        return model.blocks[layer].ffn.activation
    if family == "gpt2":
        return model.h[layer].mlp.act
    if family == "pythia":
        return model.layers[layer].mlp.act
    raise ValueError(f"Unknown family: {family}")


def install_scoring_lesion(
    model: nn.Module,
    groups: Dict[int, List[int]],
    family: str = "custom",
) -> List:
    """Zero the neurons' outputs at every forward pass, leaving the weights alone.

    This is the no-retrain lesion: the model is trained intact and the
    neurons are silenced only while scoring. Remove the returned hooks with
    remove_lesion_hooks to restore the model.
    """
    handles = []
    for layer, indices in groups.items():
        if not indices:
            continue
        idx = torch.as_tensor(sorted(indices), dtype=torch.long)

        def hook(module, inputs, output, idx=idx):
            out = output.clone()
            out[..., idx.to(output.device)] = 0
            return out

        handles.append(activation_module(model, family, layer).register_forward_hook(hook))
    return handles
