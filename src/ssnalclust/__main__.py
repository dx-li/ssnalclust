"""Allow invoking ``ssnalclust`` via ``python -m ssnalclust``."""


from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
