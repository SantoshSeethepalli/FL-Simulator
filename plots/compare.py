import json
import matplotlib.pyplot as plt
import os


def load_metrics(name):
    path = f"metrics/{name}.json"
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def plot_metric(metric_name, mechanisms):
    plt.figure()
    for m in mechanisms:
        data = load_metrics(m)
        if data is not None:
            plt.plot(data[metric_name], label=m)
    plt.xlabel("Round")
    plt.ylabel(metric_name.capitalize())
    plt.title(f"{metric_name.capitalize()} per Round")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    mechanisms = ["ARN", "DP_GAUSS", "DP_LAPLACE"]

    plot_metric("accuracy", mechanisms)
    plot_metric("loss", mechanisms)
    plot_metric("time", mechanisms)


if __name__ == "__main__":
    main()