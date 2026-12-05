"""Print the effective configuration (defaults + configs/*.yaml)."""

import sys

import yaml

from ecg_phase_ai.config import ConfigError, config_to_dict, load_config


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 1
    print(yaml.safe_dump(config_to_dict(config), sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
