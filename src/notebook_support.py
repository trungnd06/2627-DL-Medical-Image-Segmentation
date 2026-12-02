"""Notebook presentation helpers. All reading/writing happens on explicit calls."""

from pathlib import Path

from .comparison import (
    ablation_table, compare_saved_runs, find_validation_run, load_run_summary,
    run_metrics_table, select_completed_runs,
)


def display_image(path):
    """Detach pixels before closing the file, including on Windows."""
    from PIL import Image
    from IPython.display import display
    with Image.open(path) as image:
        display(image.copy())


def show_run_results(project_root, experiment, *, run_dir=None, include_before=False):
    from IPython.display import Markdown, display
    from .visualization import plot_run_history

    directory = find_validation_run(project_root, experiment, run_dir=run_dir)
    if directory is None:
        print(f'{experiment}: chưa có lượt full hoàn tất khớp split hiện tại.')
        return None
    display(Markdown(f'### {experiment} — `{directory.name}`'))
    display(Markdown(run_metrics_table(directory)))
    display_image(plot_run_history(directory))
    figures = [('predictions_best.png', 'Checkpoint được chọn')]
    if include_before:
        figures.insert(0, ('predictions_before.png', 'Trước fine-tuning'))
    for filename, title in figures:
        display(Markdown(f'**{title}**'))
        display_image(directory / filename)
    return directory


def show_ablation_results(project_root, *, run_dirs=None):
    from IPython.display import Markdown, display
    from .visualization import plot_ablation_curves

    runs = select_completed_runs(project_root, ('A1', 'M2'), run_dirs=run_dirs)
    if not all(runs.values()):
        print('Cần đủ lượt A1/M2 full hoàn tất trên cùng split.')
        return
    a1, m2 = (load_run_summary(runs[name]) for name in ('A1', 'M2'))
    if (a1['metadata']['split_sha256'] != m2['metadata']['split_sha256']
            or a1['scores'].keys() != m2['scores'].keys()):
        raise ValueError('Cần cùng split và cùng danh sách validation.')
    display_image(plot_ablation_curves(runs['A1'], runs['M2']))
    display(Markdown(ablation_table(runs['A1'], runs['M2'])))


def show_model_comparison(project_root, experiments, *, run_dirs=None, plot=False):
    from IPython.display import Markdown, display
    from .visualization import plot_architecture_curves

    runs = select_completed_runs(project_root, experiments, run_dirs=run_dirs)
    display(Markdown(compare_saved_runs(project_root, run_dirs=runs, experiments=experiments)))
    if plot and all(runs.values()):
        display_image(plot_architecture_curves(project_root, runs))
    return runs


def show_architecture_analysis(project_root, *, run_dirs=None):
    from IPython.display import Markdown, display
    from .model_analysis import analyze_architecture_runs, MODELS

    runs = select_completed_runs(project_root, MODELS, run_dirs=run_dirs)
    if not all(runs.values()):
        print('Cần đủ lượt M1/M2/M3 full hoàn tất trên cùng split.')
        return None
    analysis = analyze_architecture_runs(project_root, runs)
    display(Markdown(analysis['markdown']))
    return analysis


def show_architecture_predictions(project_root, *, run_dirs=None, device='auto'):
    from .model_analysis import analyze_architecture_runs, MODELS
    from .training import select_device
    from .visualization import save_architecture_predictions

    runs = select_completed_runs(project_root, MODELS, run_dirs=run_dirs)
    if not all(runs.values()):
        raise RuntimeError('Cần đủ M1/M2/M3 full và best.pt trước khi vẽ.')
    analysis = analyze_architecture_runs(project_root, runs)
    path = save_architecture_predictions(project_root, runs, analysis['example_ids'],
                                         device=select_device(device))
    display_image(path)
    return path


def show_tensorboard_exports(project_root, models=('M1', 'M2', 'M3', 'A1')):
    from .experiment_logging import export_tensorboard

    runs = select_completed_runs(project_root, models)
    exports = export_tensorboard(project_root, runs=[(name, path) for name, path in runs.items() if path is not None])
    for item in exports:
        print(item['model'], item['log_dir'].relative_to(Path(project_root)), '| cached:', item['cached'])
    if not exports:
        print('Chưa có lượt full hoàn tất khớp split.')
    return exports


def show_loss_comparison(project_root, *, run_dirs=None):
    from IPython.display import Markdown, display
    from .loss_comparison import compare_loss_runs, plot_loss_comparison

    report = compare_loss_runs(project_root, run_dirs=run_dirs)
    display(Markdown(report['markdown']))
    if not report['missing']:
        display_image(plot_loss_comparison(project_root, run_dirs=run_dirs))
    return report


def show_loss_predictions(project_root, *, run_dirs=None, device='auto'):
    from .loss_comparison import save_loss_predictions
    from .training import select_device

    path = save_loss_predictions(project_root, run_dirs=run_dirs, device=select_device(device))
    display_image(path)
    return path


def show_sam_results(project_root, *, run_dir=None, split='val', config_path='configs/sam.yaml'):
    """Tables/figures from saved S1/S2 masks; does not load or run SAM."""
    from IPython.display import Markdown, display
    from .sam_reporting import plot_sam_metrics, plot_sam_predictions, report_sam

    result = report_sam(project_root, run_dir=run_dir, split=split, config_path=config_path)
    if result is None:
        print(f'SAM: chưa có lượt full hoàn tất khớp dữ liệu và protocol hiện tại ({split}).')
        return None
    display(Markdown(result['markdown']))
    display_image(plot_sam_metrics(result))
    path = plot_sam_predictions(result)
    if path is not None:
        display_image(path)
    return result
