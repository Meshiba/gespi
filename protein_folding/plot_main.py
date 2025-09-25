import argparse
from utils_plot import load_and_plot

def get_args():
    parser = argparse.ArgumentParser(description="Plot experiments.")
    parser.add_argument("-p", "--plot_dir", required=True, help="Path to save plots")
    parser.add_argument("-r", "--results_dir", required=True, help="Path to results.")
    parser.add_argument("--x", type=str, default=None)
    parser.add_argument("--epsilon", type=float, default=0.4, help="Epsilon parameter.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Miscoverage level.")
    parser.add_argument('kwargs', nargs="*", help="Additional key-value pairs to filter results when the result directories contain multiple parameter configurations.")
    args = parser.parse_args()
    kwargs = dict(arg.split('=') for arg in args.kwargs if '=' in arg)
    return args, kwargs


if __name__ == "__main__":
    args, kwargs = get_args()
    load_and_plot(args.plot_dir, args.results_dir, args.x, methods2plot= ['CRC', 'CRC (synth)', 'GESPI'], alpha=args.alpha, epsilon=args.epsilon, **kwargs)
