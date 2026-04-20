# plotting the results of the testing scripts' outputted CSVs

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
# loading the CSV result files
def load_epoch_results(results_dir: Path) -> pd.DataFrame:
    rows = []

    for run_dir in results_dir.iterdir():
        if not run_dir.is_dir():
            continue

        csv_path = run_dir / "epoch_metrics.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        # Use the final epoch as the run summary
        last = df.iloc[-1].to_dict()
        last["run_name"] = run_dir.name
        rows.append(last)

    if not rows:
        raise FileNotFoundError("No epoch_metrics.csv files found in results/")

    out = pd.DataFrame(rows)

    # Make labels shorter for plotting
    out["label"] = (
        out["run_name"]
        .str.replace("resnet18_", "", regex=False)
        .str.replace("resnet50_", "resnet50_", regex=False)
        .str.replace("_mode-", "\nmode=", regex=False)
        .str.replace("_delay-", "\ndelay=", regex=False)
        .str.replace("_cpuwork-", "\ncpu=", regex=False)
        .str.replace("_workers-", "\nworkers=", regex=False)
        .str.replace("_pin-", "\npin=", regex=False)
        .str.replace("_bs-", "\nbs=", regex=False)
    )

    return out

# bar chart
def save_bar_chart(df: pd.DataFrame, column: str, ylabel: str, filename: str):
    plt.figure(figsize=(12, 6))
    plt.bar(df["label"], df[column])
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def main():
    df = load_epoch_results(RESULTS_DIR)

    df = df.sort_values("samples_per_second", ascending=False)
    df.to_csv("results_summary.csv", index=False)

    save_bar_chart(df, "samples_per_second", "Samples / second", "throughput.png")
    save_bar_chart(df, "avg_data_time_s", "Average data time (s)", "data_time.png")
    save_bar_chart(df, "avg_h2d_time_s", "Average H2D time (s)", "h2d_time.png")
    save_bar_chart(df, "avg_compute_time_s", "Average compute time (s)", "compute_time.png")
    save_bar_chart(df, "avg_total_step_time_s", "Average total step time (s)", "total_step_time.png")

    print("Saved:")
    print("- results_summary.csv")
    print("- throughput.png")
    print("- data_time.png")
    print("- h2d_time.png")
    print("- compute_time.png")
    print("- total_step_time.png")

if __name__ == "__main__":
    main()