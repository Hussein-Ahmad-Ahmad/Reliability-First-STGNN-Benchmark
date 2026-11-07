"""Render the existing IG overlap data with descriptive labels and no inference."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIGURE = 'figures/appendix/xai5_ig_sensor_consensus.png'
MODELS = ['D2STGNN', 'MegaCRN', 'MTGNN', 'STNorm', 'STGCN-Cheb', 'STID', 'STAEformer']
ORIGINAL_DISPLAY = [67, 166, 90, 203, 96, 123, 35, 16, 196, 57, 93, 149, 105, 107, 176, 163, 0, 2, 28, 162]
ORIGINAL_COUNTS = [4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplement', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--records-path', type=Path, required=True)
    parser.add_argument('--previous-figure', type=Path)
    args = parser.parse_args()
    inputs, sets = {}, []
    archive_path = args.supplement
    with zipfile.ZipFile(archive_path) as archive:
        for model in MODELS:
            name = model.replace('STGCN-Cheb', 'STGCNChebGraphConv')
            path = f'results/task3_explainability/integrated_gradients/{name}_METR-LA_ig_results.json'
            data = archive.read(path)
            inputs[path] = hashlib.sha256(data).hexdigest()
            sensors = list(map(int, json.loads(data)['top_10_sensors']))
            assert len(sensors) == len(set(sensors)) == 10
            sets.append(sensors)
    counts = Counter(s for values in sets for s in values)
    display = [s for s, _ in counts.most_common(20)]
    frequencies = [counts[s] for s in display]
    assert display == ORIGINAL_DISPLAY and frequencies == ORIGINAL_COUNTS
    matrix = np.array([[int(s in values) for s in display] for values in sets])
    assert matrix.sum(axis=0).tolist() == ORIGINAL_COUNTS
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14,
                         'axes.titlesize': 16, 'axes.labelsize': 14,
                         'xtick.labelsize': 13, 'ytick.labelsize': 14,
                         'legend.fontsize': 12, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(13, 4.4), dpi=240, sharex=True,
                             gridspec_kw={'height_ratios': [1, 1.45]})
    fig.subplots_adjust(left=.135, right=.99, top=.80, bottom=.19, hspace=.13)
    fig.suptitle('Integrated Gradients top-10 sensor overlap (METR-LA)', fontsize=18, fontweight='bold', y=.98)
    colors = ['#EF5350' if v >= 3 else '#FFA726' if v == 2 else '#9FB0B8' for v in frequencies]
    axes[0].bar(range(20), frequencies, color=colors, width=.72)
    axes[0].set_ylim(0, 5)
    axes[0].set_yticks([0, 2, 3, 4])
    axes[0].set_ylabel('Model count')
    axes[0].axhline(3, color='#EF5350', linestyle='--', linewidth=1.1, label='Included in 3+ models')
    axes[0].axhline(2, color='#FFA726', linestyle=':', linewidth=1.1, label='Included in 2 models')
    axes[0].legend(loc='upper right', frameon=False, ncol=2, bbox_to_anchor=(1, 1.45))
    axes[0].tick_params(axis='x', bottom=False)
    axes[1].imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto', interpolation='nearest')
    axes[1].set_yticks(range(7), MODELS)
    axes[1].set_xticks(range(20), [f'#{s}' for s in display], rotation=90)
    axes[1].tick_params(axis='both', length=0, pad=5)
    axes[1].set_xlabel('Sensor identifier')
    for row, column in np.argwhere(matrix):
        axes[1].text(column, row, '+', color='white', ha='center', va='center', fontsize=13)
    dest = args.output_dir / Path(FIGURE).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=240, facecolor='white', metadata={'Software': None, 'Author': 'Hussein Ahmad Ahmad, Seyyed Kasra Mortazavi, Taha Benarbia, Fadi Al Machot, Kyandoghere Kyamakya'})
    plt.close(fig)
    payload = {'figure_path': FIGURE, 'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
               'previous_sha256': hashlib.sha256(args.previous_figure.read_bytes()).hexdigest() if args.previous_figure and args.previous_figure.is_file() else None,
               'source_archive_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
               'input_records': inputs, 'model_order': MODELS, 'top10_sets': sets,
               'displayed_sensor_order': display, 'bar_counts': frequencies, 'membership_matrix': matrix.tolist(),
               'bar_count_checks': 20, 'membership_cells': 140,
               'original_sensor_order_preserved': display == ORIGINAL_DISPLAY,
               'numeric_data_unchanged': frequencies == ORIGINAL_COUNTS and matrix.sum(axis=0).tolist() == ORIGINAL_COUNTS,
               'scope': 'Plot presentation only. Source sensor sets and the original plotted ordering are preserved.',
               'numpy_version': np.__version__, 'matplotlib_version': matplotlib.__version__,
               'training_performed': False, 'inference_performed': False}
    args.records_path.parent.mkdir(parents=True, exist_ok=True)
    with args.records_path.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, indent=2)
        handle.write('\n')
    print('Rendered original 20 frequencies and 140 membership cells with overlap labels.')


if __name__ == '__main__':
    main()
