import click
import json
import itertools
import os
import subprocess
import sys

RESERVED_KEYS = {'executor', 'slurm'}

def is_reserved(key):
    return key in RESERVED_KEYS or key.startswith('_')

@click.command()
@click.option('--config', type=str, required=True, help="path to config JSON file")
@click.option('--name', type=str, required=True, help="experiment name")
@click.option('--index', type=int, required=True, help="index of the parameter set")
@click.option('--lang', type=str, default='python', help="language to use for the experiment")
@click.option('--source', type=str, default='experiment.py', help="name of the source file")
def execute(config, name, index, lang, source):
    with open(config, "r") as f:
        config_data = json.load(f)

    fixed_params = {k: v for k, v in config_data.items() if not isinstance(v, list) and not is_reserved(k)}
    variable_params = {k: v for k, v in config_data.items() if isinstance(v, list) and not is_reserved(k)}

    param_combinations = list(itertools.product(*[v for v in variable_params.values()]))

    if index >= len(param_combinations):
        raise ValueError(f"Index {index} is out of range. Only {len(param_combinations)} experiments available.")

    experiment_params = {k: v for k, v in fixed_params.items()}
    experiment_params.update({
        k: param_combinations[index][i] for i, (k, v) in enumerate(variable_params.items())
    })

    experiment_params['exp_name'] = name

    executor_config = config_data.get('executor', {})
    if 'output_dir' not in experiment_params:
        experiment_params['output_dir'] = os.path.join(executor_config.get('output_dir', 'outputs'), name)

    exp_name = name
    var_parts = [f"{k}={experiment_params[k]}".replace("/", "_") for k in variable_params.keys()]
    output_filename = f"{exp_name}__{'__'.join(var_parts)}.json"

    args_list = []
    for k, v in experiment_params.items():
        if isinstance(v, bool):
            if v:
                args_list.append(f'--{k}')
        else:
            args_list.append(f'--{k} "{v}"')
    args = ' '.join(args_list)
    if lang not in ['python', 'julia']:
        raise ValueError(f"Language {lang} is not supported. Supported languages are python and julia.")

    args += f' --output_filename "{output_filename}"'

    python_exe = sys.executable
    if lang == 'python':
        command = f'{python_exe} src/{source} {args}'
    elif lang == 'julia':
        command = f'julia --project=. -J dyn_sysimage.so src/{source} {args}'

    output_dir = os.path.join(executor_config.get('output_dir', 'outputs'), name)
    os.makedirs(output_dir, exist_ok=True)

    log_dir = os.path.join(executor_config.get('log_dir', 'outputs/logs'), name)
    os.makedirs(log_dir, exist_ok=True)

    log_base = output_filename.replace('.json', '')
    stdout_path = f"{log_dir}/{log_base}.out"
    stderr_path = f"{log_dir}/{log_base}.err"

    with open(stdout_path, 'w') as stdout_file, open(stderr_path, 'w') as stderr_file:
        result = subprocess.run(
            command,
            shell=True,
            stdout=stdout_file,
            stderr=stderr_file
        )

    if result.returncode != 0:
        click.echo(f"Experiment {output_filename} failed with exit code {result.returncode}; "
                   f"see {stderr_path}", err=True)
        sys.exit(result.returncode if result.returncode > 0 else 1)
    output_path = os.path.join(experiment_params['output_dir'], output_filename)
    if not os.path.exists(output_path):
        click.echo(f"Experiment {output_filename} exited 0 but did not write {output_path}; "
                   f"see {stderr_path}", err=True)
        sys.exit(1)

    return


if __name__ == '__main__':
    execute()
