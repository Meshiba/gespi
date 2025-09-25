import yaml
list_args = ['methods', 'alpha']


def load_config(config_path, base_config_path='./config_files/base_config.yml'):
    base_config = load_yml_config(base_config_path)
    base_params = base_config['run_params']
    base_data_params = base_config['data_params']

    override_config = load_yml_config(config_path)
    override_params = override_config['run_params']
    override_data_params = override_config['data_params']

    params = {**base_params, **override_params}
    data_params = {**base_data_params, **override_data_params}
    params = get_all_params(params)
    return data_params, params


def get_all_params(config):
    list_params = get_list_params(config)
    if len(list_params) == 0:
        return [config.copy()]
    all_params = []
    param = list_params[0]
    param_values = config[param]
    curr_config = config.copy()
    for v in param_values:
        curr_config[param] = v
        curr_params = get_all_params(curr_config)
        all_params.extend(curr_params)
    return all_params


def load_yml_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)


def get_list_params(params):
    list_params = []
    for k, v in params.items():
        if isinstance(v, list) and k not in list_args:
            list_params.append(k)
    return list_params
