"""ST-GNN architecture and independent model verification."""

import json

import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    DATA_FILES,
    INPUT_DAYS,
    FORECAST_HORIZON,
    RESULTS_DIR,
    CHECKPOINT_DIR,
)

EXPECTED_SERIES_COUNT = 30490
EXPECTED_PARAMETER_COUNT = 11079

GRAPH_PATH = (
    RESULTS_DIR / "graph" / "canonical_historical_similarity_graph.pt"
)


class WeightedGraphLayer(nn.Module):
    """Edge-weighted neighbour aggregation followed by a linear layer."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, edge_weight):
        # source = selected neighbour; target = centre receiving its message.
        source = edge_index[0]
        target = edge_index[1]

        messages = x[source] * edge_weight.unsqueeze(1)

        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, target, messages)

        # Weighted mean aggregation.
        weight_sum = torch.zeros(
            x.size(0), dtype=x.dtype, device=x.device
        )
        weight_sum.index_add_(0, target, edge_weight)

        aggregated = aggregated / weight_sum.clamp_min(1e-12).unsqueeze(1)

        return self.linear(aggregated)


class STGNN(nn.Module):
    """ST-GNN matching the original notebook architecture."""

    def __init__(
        self,
        input_days: int = INPUT_DAYS,
        forecast_horizon: int = FORECAST_HORIZON,
        hidden_dim: int = 32,
    ):
        super().__init__()

        self.input_length = input_days
        self.hidden_dim = hidden_dim
        self.forecast_horizon = forecast_horizon

        self.temporal_encoder = nn.Sequential(
            nn.Linear(input_days, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )

        # Keep this name consistent with the original notebook.
        self.graph_linear = nn.Linear(hidden_dim, hidden_dim)

        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_horizon),
        )

    def graph_convolution(self, x, edge_index, edge_weight):
        # source = selected neighbour; target = centre receiving its message.
        source = edge_index[0]
        target = edge_index[1]

        messages = x[source] * edge_weight.unsqueeze(1)

        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, target, messages)

        weight_sum = torch.zeros(
            x.size(0), dtype=x.dtype, device=x.device
        )
        weight_sum.index_add_(0, target, edge_weight)

        # A zero denominator can occur for an all-zero historical series whose
        # selected cosine similarities are all zero. In that case the spatial
        # aggregate remains zero and the temporal residual path is preserved.
        aggregated = aggregated / weight_sum.clamp_min(1e-12).unsqueeze(1)

        return self.graph_linear(aggregated)

    def forward(self, x, edge_index, edge_weight):
        temporal_features = self.temporal_encoder(x)

        spatial_features = self.graph_convolution(
            temporal_features,
            edge_index,
            edge_weight,
        )

        # Exact residual activation placement from the notebook.
        combined = temporal_features + torch.relu(spatial_features)

        return self.forecast_head(combined)



def load_and_validate_graph():
    """Load the saved graph and verify its node order."""

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"Graph artifact not found: {GRAPH_PATH}"
        )

    graph = torch.load(
        GRAPH_PATH,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "edge_index",
        "edge_weight",
        "node_ids",
        "num_nodes",
        "num_edges",
        "top_k",
    }

    missing = required_keys.difference(graph.keys())
    if missing:
        raise ValueError(f"Graph artifact is missing keys: {missing}")

    # Read only the series identifiers, preserving CSV row order.
    sales_ids = pd.read_csv(
        DATA_FILES["sales_validation"],
        usecols=["id"],
    )["id"].astype(str).tolist()

    graph_ids = [str(value) for value in graph["node_ids"]]

    if sales_ids != graph_ids:
        raise ValueError(
            "Node-order mismatch: graph node IDs do not exactly "
            "match the sales CSV row order."
        )

    if len(sales_ids) != EXPECTED_SERIES_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SERIES_COUNT} series; "
            f"found {len(sales_ids)}."
        )

    edge_index = graph["edge_index"].long()
    edge_weight = graph["edge_weight"].float()

    if edge_index.shape != (2, graph["num_edges"]):
        raise ValueError("Invalid edge_index shape.")

    if edge_weight.shape != (graph["num_edges"],):
        raise ValueError("Invalid edge_weight shape.")

    if graph["num_nodes"] != EXPECTED_SERIES_COUNT:
        raise ValueError("Unexpected graph node count.")

    if edge_index.min().item() < 0:
        raise ValueError("Graph contains a negative node index.")

    if edge_index.max().item() >= EXPECTED_SERIES_COUNT:
        raise ValueError("Graph contains an out-of-range node index.")

    if not torch.isfinite(edge_weight).all():
        raise ValueError("Graph contains non-finite edge weights.")

    if (edge_index[0] == edge_index[1]).any():
        raise ValueError("Graph contains self-loops.")

    if (edge_weight < 0).any():
        raise ValueError("Graph contains negative similarity weights.")

    # source=selected neighbour, target=centre: each centre must receive top_k.
    received_counts = torch.bincount(
        edge_index[1], minlength=EXPECTED_SERIES_COUNT
    )
    if not torch.all(received_counts == int(graph["top_k"])):
        raise ValueError(
            "Graph orientation/degree check failed. Rebuild the graph with "
            "the corrected graph_construction.py before training."
        )

    return graph, edge_index, edge_weight


def verify_model():
    """Run architecture, graph, and forward-pass checks. No training."""

    print("=" * 70)
    print("ST-GNN MODEL VERIFICATION")
    print("=" * 70)

    graph, edge_index, edge_weight = load_and_validate_graph()

    print("\nGraph compatibility")
    print("-" * 45)
    print(f"Nodes: {graph['num_nodes']}")
    print(f"Edges: {graph['num_edges']}")
    print(f"Top-k: {graph['top_k']}")
    print("Node ordering: EXACT MATCH")
    print("Graph loading: PASSED")

    model = STGNN(
        input_days=INPUT_DAYS,
        forecast_horizon=FORECAST_HORIZON,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nModel architecture")
    print("-" * 45)
    print(model)
    print(f"\nTrainable parameters: {parameter_count:,}")

    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_PARAMETER_COUNT:,} parameters, "
            f"but found {parameter_count:,}."
        )

    # Use a deterministic synthetic input to verify dimensions.
    # This is not real data and is not used for training.
    torch.manual_seed(42)
    dummy_input = torch.zeros(
        EXPECTED_SERIES_COUNT,
        INPUT_DAYS,
        dtype=torch.float32,
    )

    model.eval()

    with torch.inference_mode():
        output = model(
            dummy_input,
            edge_index,
            edge_weight,
        )

    expected_shape = (
        EXPECTED_SERIES_COUNT,
        FORECAST_HORIZON,
    )

    if tuple(output.shape) != expected_shape:
        raise AssertionError(
            f"Expected output shape {expected_shape}, "
            f"got {tuple(output.shape)}."
        )

    if not torch.isfinite(output).all():
        raise AssertionError("Model output contains non-finite values.")

    print("\nForward-pass verification")
    print("-" * 45)
    print(f"Input shape: {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print("Output finite: YES")
    print("Training performed: NO")

    summary = {
        "model": "STGNN",
        "input_shape": list(dummy_input.shape),
        "output_shape": list(output.shape),
        "input_days": INPUT_DAYS,
        "forecast_horizon": FORECAST_HORIZON,
        "num_nodes": graph["num_nodes"],
        "num_edges": graph["num_edges"],
        "top_k": graph["top_k"],
        "node_order_verified": True,
        "trainable_parameters": parameter_count,
        "forward_pass_verified": True,
        "training_performed": False,
        "graph_path": str(GRAPH_PATH),
    }

    summary_path = RESULTS_DIR / "forecasting" / "stgnn_model_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("ST-GNN MODEL VERIFICATION PASSED")
    print("=" * 70)
    print(f"Summary saved: {summary_path}")

    return model