"""
Prediction CLI Script
=====================

Command-line tool to predict startup profit.

Usage:
    python scripts/predict_cli.py --rd_spend 100000
    python scripts/predict_cli.py --rd_spend 100000 --admin 120000 --marketing 300000 --state "New York"
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import predict_with_simple_model, predict_with_full_model


def main():
    parser = argparse.ArgumentParser(
        description="🔮 Predict startup profit based on spending data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Simple model (R&D Spend only):
    python scripts/predict_cli.py --rd_spend 100000

  Full model (all features):
    python scripts/predict_cli.py --rd_spend 100000 --admin 120000 --marketing 300000 --state "New York"
        """
    )

    parser.add_argument("--rd_spend", type=float, required=True,
                        help="R&D Spend amount ($)")
    parser.add_argument("--admin", type=float, default=None,
                        help="Administration Spend amount ($)")
    parser.add_argument("--marketing", type=float, default=None,
                        help="Marketing Spend amount ($)")
    parser.add_argument("--state", type=str, default=None,
                        choices=["California", "Florida", "New York"],
                        help="State (California, Florida, or New York)")
    parser.add_argument("--models_dir", type=str, default="models/",
                        help="Directory containing saved models")

    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("🔮 STARTUP PROFIT PREDICTOR")
    print("=" * 50)

    # Simple model
    profit_simple = predict_with_simple_model(args.rd_spend, args.models_dir)
    print(f"\n📊 Simple Model (R&D Spend only):")
    print(f"   R&D Spend       = ${args.rd_spend:>12,.2f}")
    print(f"   Predicted Profit = ${profit_simple:>12,.2f}")

    # Full model (if all params provided)
    if all([args.admin, args.marketing, args.state]):
        profit_full = predict_with_full_model(
            args.rd_spend, args.admin, args.marketing, args.state,
            args.models_dir
        )
        print(f"\n📊 Full Model (all features):")
        print(f"   R&D Spend        = ${args.rd_spend:>12,.2f}")
        print(f"   Administration   = ${args.admin:>12,.2f}")
        print(f"   Marketing Spend  = ${args.marketing:>12,.2f}")
        print(f"   State            = {args.state}")
        print(f"   Predicted Profit = ${profit_full:>12,.2f}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
