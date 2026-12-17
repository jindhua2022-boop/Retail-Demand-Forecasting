"""Construct and validate the canonical historical-demand similarity graph."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    INPUT_DAYS,
    TRAIN_END_DAY,
    GRAPH_TOP_K,
    RESULTS_DIR,
)

from .data_preprocessing import load_sales_validation


EXPECTED_SERIES_COUNT = 30490
GRAPH_BATCH_SIZE = 512


def build_and_save_graph():
    """
    Construct a directed top-k historical-demand similarity graph.

    Graph construction:
        1. Use the last INPUT_DAYS of the training period.
        2. Apply log1p transformation.
        3. Normalize each node's temporal feature vector.
        4. Calculate cosine similarity.
        5. Exclude self-connections.
        6. Retain the top-k neighbours for each node.
        7. Save and reload the graph for integrity verification.

    Returns:
        Dictionary containing graph construction metadata.
    """

    print("=" * 70)
    print("CANONICAL HISTORICAL-DEMAND GRAPH CONSTRUCTION")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Validate configuration
    # ---------------------------------------------------------
    if INPUT_DAYS <= 0:
        raise ValueError("INPUT_DAYS must be positive.")

    if GRAPH_TOP_K <= 0:
        raise ValueError("GRAPH_TOP_K must be positive.")

    if GRAPH_BATCH_SIZE <= 0:
        raise ValueError("GRAPH_BATCH_SIZE must be positive.")

    if TRAIN_END_DAY < INPUT_DAYS:
        raise ValueError(
            "Training period is shorter than graph input history."
        )

    graph_start_day = TRAIN_END_DAY - INPUT_DAYS + 1
    graph_end_day = TRAIN_END_DAY

    graph_day_columns = [
        f"d_{day}"
        for day in range(
            graph_start_day,
            graph_end_day + 1,
        )
    ]

    # ---------------------------------------------------------
    # 2. Load training-period sales data
    # ---------------------------------------------------------
    sales = load_sales_validation()

    required_columns = ["id"] + graph_day_columns

    missing_columns = [
        column
        for column in required_columns
        if column not in sales.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing graph input columns: {missing_columns[:10]}"
        )

    if len(sales) != EXPECTED_SERIES_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SERIES_COUNT} series, "
            f"found {len(sales)}."
        )

    node_ids = sales["id"].astype(str).to_numpy()

    if len(np.unique(node_ids)) != EXPECTED_SERIES_COUNT:
        raise ValueError(
            "Duplicate or invalid node IDs found."
        )

    graph_input = sales[graph_day_columns].to_numpy(
        dtype=np.float32
    )

    expected_shape = (
        EXPECTED_SERIES_COUNT,
        INPUT_DAYS,
    )

    if graph_input.shape != expected_shape:
        raise ValueError(
            f"Expected graph input shape {expected_shape}, "
            f"found {graph_input.shape}."
        )

    if not np.isfinite(graph_input).all():
        raise ValueError(
            "Graph input contains non-finite values."
        )

    if (graph_input < 0).any():
        raise ValueError(
            "Negative demand values found in graph input."
        )

    print("\nGraph input information")
    print("-" * 45)
    print("Number of nodes:", len(node_ids))
    print("Input shape:", graph_input.shape)
    print(
        f"Historical period: d_{graph_start_day} "
        f"to d_{graph_end_day}"
    )
    print("Validation data used: NO")
    print("Holdout data used: NO")

    # ---------------------------------------------------------
    # 3. Log transformation
    # ---------------------------------------------------------
    graph_tensor = torch.tensor(
        graph_input,
        dtype=torch.float32,
        device="cpu",
    )

    graph_tensor = torch.log1p(graph_tensor)

    if not torch.isfinite(graph_tensor).all():
        raise ValueError(
            "Non-finite values after log1p transformation."
        )

    # ---------------------------------------------------------
    # 4. Node-wise L2 normalization
    # ---------------------------------------------------------
    normalized_features = F.normalize(
        graph_tensor,
        p=2,
        dim=1,
    )

    if normalized_features.shape != expected_shape:
        raise AssertionError(
            "Unexpected normalized feature shape."
        )

    if not torch.isfinite(normalized_features).all():
        raise ValueError(
            "Normalized graph features contain non-finite values."
        )

    print("\nNormalized feature information")
    print("-" * 45)
    print("Feature shape:", tuple(normalized_features.shape))
    print("Normalization: L2, row-wise")
    print("Transformation: log1p")

    # ---------------------------------------------------------
    # 5. Construct top-k cosine similarity graph
    # ---------------------------------------------------------
    num_nodes = normalized_features.shape[0]
    top_k = GRAPH_TOP_K

    if top_k >= num_nodes:
        raise ValueError(
            "GRAPH_TOP_K must be smaller than the node count."
        )

    edge_sources = []
    edge_targets = []
    edge_weights = []

    print("\nConstructing graph...")
    print("-" * 45)

    with torch.no_grad():

        for start in range(
            0,
            num_nodes,
            GRAPH_BATCH_SIZE,
        ):

            end = min(
                start + GRAPH_BATCH_SIZE,
                num_nodes,
            )

            batch_features = normalized_features[
                start:end
            ]

            # Cosine similarity because features are L2 normalized.
            similarity = torch.mm(
                batch_features,
                normalized_features.T,
            )

            # Remove self-connections.
            local_rows = torch.arange(
                end - start,
                dtype=torch.long,
            )

            global_columns = torch.arange(
                start,
                end,
                dtype=torch.long,
            )

            similarity[
                local_rows,
                global_columns,
            ] = -float("inf")

            # For each centre node (row), select its top-k most similar neighbours.
            top_values, top_indices = torch.topk(
                similarity,
                k=top_k,
                dim=1,
                largest=True,
                sorted=True,
            )

            # Message-passing direction: selected neighbour -> centre node.
            # Every centre receives messages from its own top-k neighbours.
            centre_nodes = torch.arange(
                start,
                end,
                dtype=torch.long,
            ).unsqueeze(1).expand(-1, top_k)

            edge_sources.append(top_indices.reshape(-1))
            edge_targets.append(centre_nodes.reshape(-1))

            edge_weights.append(
                top_values.reshape(-1)
            )

            print(
                f"Processed nodes: {end:,} / {num_nodes:,}"
            )

            del similarity
            del top_values
            del top_indices

    # ---------------------------------------------------------
    # 6. Assemble graph tensors
    # ---------------------------------------------------------
    edge_index = torch.stack(
        [
            torch.cat(edge_sources),
            torch.cat(edge_targets),
        ],
        dim=0,
    ).to(torch.long)

    edge_weight = torch.cat(
        edge_weights
    ).to(torch.float32)

    num_edges = edge_index.shape[1]

    # ---------------------------------------------------------
    # 7. Graph integrity checks
    # ---------------------------------------------------------
    if edge_index.shape != (
        2,
        num_nodes * top_k,
    ):
        raise AssertionError(
            f"Unexpected edge_index shape: {edge_index.shape}"
        )

    if edge_weight.shape != (num_nodes * top_k,):
        raise AssertionError(
            f"Unexpected edge_weight shape: {edge_weight.shape}"
        )

    if edge_index.dtype != torch.long:
        raise AssertionError(
            "edge_index must use torch.long."
        )

    if edge_weight.dtype != torch.float32:
        raise AssertionError(
            "edge_weight must use torch.float32."
        )

    if not torch.isfinite(edge_weight).all():
        raise ValueError(
            "Graph contains non-finite edge weights."
        )

    if edge_index.min().item() < 0:
        raise ValueError(
            "Graph contains negative node indices."
        )

    if edge_index.max().item() >= num_nodes:
        raise ValueError(
            "Graph contains out-of-range node indices."
        )

    self_loops = (
        edge_index[0] == edge_index[1]
    ).sum().item()

    if self_loops != 0:
        raise AssertionError(
            f"Expected zero self-loops, found {self_loops}."
        )

    # Every centre (message-receiving target) receives exactly top_k messages.
    incoming_counts = torch.bincount(edge_index[1], minlength=num_nodes)
    if not torch.all(incoming_counts == top_k):
        raise AssertionError(
            "Not every node receives exactly top_k neighbour messages."
        )

    # Check that each node's selected neighbours are unique.
    unique_edge_count = torch.unique(
        edge_index,
        dim=1,
    ).shape[1]

    if unique_edge_count != num_edges:
        raise AssertionError(
            "Duplicate directed edges detected."
        )

    # log1p demand vectors are non-negative, so their cosine
    # similarities should not be materially negative.
    if edge_weight.min().item() < -1e-6:
        raise AssertionError(
            "Unexpected negative cosine similarity."
        )

    if edge_weight.max().item() > 1.0 + 1e-5:
        raise AssertionError(
            "Cosine similarity exceeds its valid upper bound."
        )

    print("\nGraph integrity checks")
    print("-" * 45)
    print("Node count:", num_nodes)
    print("Edge count:", num_edges)
    print("Expected edges:", num_nodes * top_k)
    print("Top-k:", top_k)
    print("Self-loops:", self_loops)
    print("Unique directed edges:", unique_edge_count)
    print("Exactly top-k selected-neighbour messages received per node: YES")
    print("All edge weights finite: YES")
    print("Minimum edge weight:", edge_weight.min().item())
    print("Maximum edge weight:", edge_weight.max().item())
    print("Mean edge weight:", edge_weight.mean().item())

    # ---------------------------------------------------------
    # 8. Save graph artifact
    # ---------------------------------------------------------
    output_dir = RESULTS_DIR / "graph"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    graph_path = (
        output_dir / "canonical_historical_similarity_graph.pt"
    )

    graph_metadata = {
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "top_k": int(top_k),
        "input_days": int(INPUT_DAYS),
        "training_end_day": int(TRAIN_END_DAY),
        "graph_input_start_day": int(graph_start_day),
        "graph_input_end_day": int(graph_end_day),
        "graph_input_columns": graph_day_columns,
        "transformation": "log1p",
        "normalization": "row-wise L2",
        "similarity": "cosine similarity",
        "directed": True,
        "edge_index_convention": "source=selected_neighbour,target=centre_node",
        "aggregation": "each centre receives its own top-k cosine-similar neighbours",
        "self_loops": int(self_loops),
        "source": "training_period_only",
    }

    graph_artifact = {
        "edge_index": edge_index.cpu(),
        "edge_weight": edge_weight.cpu(),
        "node_ids": node_ids.tolist(),
        "metadata": graph_metadata,
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "top_k": int(top_k),
    }

    torch.save(
        graph_artifact,
        graph_path,
    )

    # ---------------------------------------------------------
    # 9. Reload and verify saved artifact
    # ---------------------------------------------------------
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph artifact was not saved: {graph_path}"
        )

    saved_graph = torch.load(
        graph_path,
        map_location="cpu",
        weights_only=True,
    )

    if not torch.equal(
        saved_graph["edge_index"],
        edge_index.cpu(),
    ):
        raise AssertionError(
            "Saved edge_index does not match original graph."
        )

    if not torch.equal(
        saved_graph["edge_weight"],
        edge_weight.cpu(),
    ):
        raise AssertionError(
            "Saved edge_weight does not match original graph."
        )

    if saved_graph["node_ids"] != node_ids.tolist():
        raise AssertionError(
            "Saved node ordering does not match sales data."
        )

    if saved_graph["num_nodes"] != num_nodes:
        raise AssertionError(
            "Saved node count mismatch."
        )

    if saved_graph["num_edges"] != num_edges:
        raise AssertionError(
            "Saved edge count mismatch."
        )

    if saved_graph["top_k"] != top_k:
        raise AssertionError(
            "Saved top-k mismatch."
        )

    # ---------------------------------------------------------
    # 10. Save graph summary
    # ---------------------------------------------------------
    summary = {
        **graph_metadata,
        "edge_index_shape": list(edge_index.shape),
        "edge_weight_shape": list(edge_weight.shape),
        "edge_weight_min": float(edge_weight.min().item()),
        "edge_weight_max": float(edge_weight.max().item()),
        "edge_weight_mean": float(edge_weight.mean().item()),
        "unique_directed_edges": int(unique_edge_count),
        "selected_neighbour_messages_received_per_node": {
            "minimum": int(incoming_counts.min().item()),
            "maximum": int(incoming_counts.max().item()),
        },
        "graph_artifact": str(graph_path),
        "reload_verification": "passed",
    }

    summary_path = (
        output_dir / "graph_construction_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    # ---------------------------------------------------------
    # 11. Final report
    # ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("GRAPH CONSTRUCTION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("Graph artifact:", graph_path)
    print("Graph summary:", summary_path)
    print("Reload verification: PASSED")

    return summary


def load_graph():
    """
    Load and validate the saved canonical graph artifact.

    Returns:
        Dictionary containing edge_index, edge_weight,
        node_ids, metadata, and graph dimensions.
    """

    graph_path = (
        RESULTS_DIR
        / "graph"
        / "canonical_historical_similarity_graph.pt"
    )

    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph artifact not found: {graph_path}. "
            "Run build_and_save_graph() first."
        )

    graph = torch.load(
        graph_path,
        map_location="cpu",
        weights_only=True,
    )

    edge_index = graph["edge_index"]
    edge_weight = graph["edge_weight"]

    if edge_index.shape != (
        2,
        graph["num_edges"],
    ):
        raise AssertionError(
            "Loaded graph edge_index shape is invalid."
        )

    if edge_weight.shape != (graph["num_edges"],):
        raise AssertionError(
            "Loaded graph edge_weight shape is invalid."
        )

    if edge_index.dtype != torch.long:
        raise AssertionError(
            "Loaded edge_index has an invalid data type."
        )

    if edge_weight.dtype != torch.float32:
        raise AssertionError(
            "Loaded edge_weight has an invalid data type."
        )

    if not torch.isfinite(edge_weight).all():
        raise ValueError(
            "Loaded graph contains non-finite weights."
        )

    if edge_index.min().item() < 0:
        raise ValueError(
            "Loaded graph contains negative node indices."
        )

    if edge_index.max().item() >= graph["num_nodes"]:
        raise ValueError(
            "Loaded graph contains invalid node indices."
        )

    if (
        edge_index[0] == edge_index[1]
    ).any():
        raise AssertionError(
            "Loaded graph contains self-loops."
        )

    return graph
