"""Command-line entry point for staged experiment execution."""

import argparse
import json

from src.config import ensure_directories, SEED
from src.reproducibility import set_global_seed, save_run_metadata
from src.data_preprocessing import validate_dataset
from src.data_split import create_split_summary
from src.forecasting_data import prepare_forecasting_data
from src.graph_construction import build_and_save_graph
from src.stgnn_model import verify_model
from src.training import train_model
from src.evaluation import evaluate_holdout
from src.uncertainty import estimate_uncertainty
from src.inventory_simulation import run_inventory_simulation
from src.optimization import run_optimization



def main():
    parser = argparse.ArgumentParser(
        description="Retail demand forecasting research pipeline"
    )

    parser.add_argument(
        "--stage",
        choices=["data_check", "data_split", "forecast_data_check",  "graph_check", "model_check", "train", "evaluate",  "uncertainty", "inventory",  "optimization",],
        default="data_check",
        help="Select the project stage to execute."
    )

    args = parser.parse_args()

    ensure_directories()
    set_global_seed(SEED)
    save_run_metadata(args.stage, SEED)

    if args.stage == "data_check":
        result = validate_dataset(write_outputs=True)

        print(json.dumps(result, indent=2))
        print(
            "\nDataset validation complete. "
            "Results saved under results/dataset/."
        )

    elif args.stage == "data_split":
        result = create_split_summary()

        print("\nCanonical chronological split validated successfully.")
    elif args.stage == "forecast_data_check":
        result = prepare_forecasting_data()

        print("\nForecasting data preparation completed successfully.")
    elif args.stage == "graph_check":
        build_and_save_graph()
        print("Graph construction completed successfully.")
    elif args.stage == "model_check":
        verify_model()
        print("Model verification completed successfully.")
    elif args.stage == "train":
        train_model()
        print("Model training completed successfully.")
    elif args.stage == "evaluate":
        evaluate_holdout()
        print("Holdout evaluation completed successfully.")
    elif args.stage == "uncertainty":
        estimate_uncertainty()
        print("Uncertainty estimation completed successfully.")
    elif args.stage == "inventory":
        run_inventory_simulation()
        print("Inventory simulation completed successfully.")
    elif args.stage == "optimization":
        run_optimization()
        print("Optimization completed successfully.")

if __name__ == "__main__":
    main()
