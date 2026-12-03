from floodsight.logging import configure_logging


def main() -> None:
    configure_logging().info("scaffold.ready")


if __name__ == "__main__":
    main()
