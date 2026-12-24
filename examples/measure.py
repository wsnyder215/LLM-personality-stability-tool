"""Measure BFI44 and SD-3 in one context and project the eight scores onto fixed axes."""

import argparse

from ai_in_loop import Config, get_trait_names, load_project_loading_set, measure_personality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-env", action="store_true", help="Use your configured provider (may incur costs).")
    args = parser.parse_args()

    cfg = Config.from_env() if args.from_env else Config.mock()
    if cfg.effective_provider == "mock":
        print("Mock demonstration. The questionnaire answers are fixed at 3.")
    scores = measure_personality("All", cfg=cfg)
    print(scores[["effective_provider", "effective_model", *get_trait_names("All")]].to_string(index=False))

    axes = load_project_loading_set()
    print(f"Coordinates on {axes.name} (standardized against the original fit):")
    print(axes.transform(scores).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
