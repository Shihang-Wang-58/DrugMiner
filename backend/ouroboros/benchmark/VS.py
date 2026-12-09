import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import torch
import pickle
import numpy as np
import pandas as pd
from model.Ouroboros import Ouroboros
from utils.chem import check_smiles_validity, is_valid_smiles
from utils.metrics import metric_functions, statistics_dict

def read_smi(smi_file, check_validity = True):
    query_smiles = pd.read_csv(smi_file, header=None, usecols=[0], sep='\s|,|;|\t| ', engine='python')
    query_smiles.columns = ['smiles']
    print(f"Note: The input raw table {smi_file} has {len(query_smiles['smiles'])} rows.")
    if check_validity:
        query_smiles['smiles'] = query_smiles['smiles'].apply(lambda x:check_smiles_validity(x))
        query_smiles = query_smiles[query_smiles['smiles']!='smiles_unvaild']
        print(f"Note:  The processed input table {smi_file} has {len(query_smiles['smiles'])} rows.")
    return query_smiles.reset_index(drop=True)

def statistics(
        total_pred_res, 
        statistics_metrics_list, 
        score_name='score', 
        ascending=False, 
        state_name='state', 
        duplicate_column='smiles'
    ):
    total_pred_res.sort_values(
        score_name, 
        ascending = ascending, 
        inplace = True,
        ignore_index = True
    )
    total_pred_res.drop_duplicates(
        subset = [duplicate_column], 
        keep = 'first', 
        inplace = True,
        ignore_index = True
    )
    y_pred = np.array(total_pred_res[score_name].to_list())
    y_true = np.array(total_pred_res[state_name].to_list())
    statistic_results = {}
    for metric in statistics_metrics_list:
        statistic_results[metric] = metric_functions[metric](y_true, y_pred)
    return statistic_results

def benchmark_vs(
    model,
    data_path,
    benchmark = 'DUD-E',
    similarity_metrics = ['Cosine', 'Pearson']
):
    data_table = pd.read_csv(f"{data_path}/{benchmark}/info.csv")
    target_list = data_table['Target'].unique().tolist()
    statistic_tables = {
        target: pd.DataFrame() 
        for target in target_list
    }
    for target in target_list:
        print(f'NOTE: evaluating on the {target}.....')
        statistic_tables[target] = pd.DataFrame(
            columns = statistics_dict['ranking'], 
            index = similarity_metrics
        )
        sub_table = data_table[data_table['Target'] == target]
        # read data
        active_smiles = read_smi(f'{data_path}/{benchmark}/{target}/actives.smi', check_validity = True)
        decoy_smiles = read_smi(f'{data_path}/{benchmark}/{target}/inactives.smi', check_validity = True)
        active_smiles['state'] = 1
        decoy_smiles['state'] = 0
        query_smiles_state_table = pd.concat([active_smiles, decoy_smiles], ignore_index=True)
        ref_smiles_list = sub_table[sub_table['type'] == 'smiles']['info'].to_list()
        for smiles in ref_smiles_list:
            if not is_valid_smiles(smiles):
                raise RuntimeError(f"{target}, {smiles}")
        pred_res = model.virtual_screening(
            ref_smiles_list = ref_smiles_list,
            query_smiles_table = query_smiles_state_table,
            smiles_column = 'smiles',
            worker_num = 2,
            similarity_metrics = similarity_metrics
        )
        for score_type in similarity_metrics:
            statistic_results = statistics(
                pred_res, 
                statistics_metrics_list = statistics_dict['ranking'], 
                duplicate_column = 'smiles', 
                score_name = score_type, 
                state_name = 'state'
            )
            for statistics_metric, value in statistic_results.items():
                statistic_tables[target].loc[[score_type],[statistics_metric]] = value
        print(statistic_tables[target])
    benchmark_results = pd.concat(statistic_tables.values()).groupby(level=0).mean().groupby(axis=1, level=0).mean()
    return benchmark_results, statistic_tables

def benchmark_scaffold_hopping(
        model,
        data_path,
        benchmark = 'cyclization',
        similarity_metrics = ['Cosine']
    ):
        print(f'NOTE: benchmarking {benchmark}')
        dataset = pd.read_csv(f'{data_path}/scaffold_hopping/{benchmark}.csv')
        dataset['state'] = dataset['State'].apply(lambda x: 1 if x == 'intra-group' else 0)
        dataset = pd.concat([
            dataset, 
            model.predict_similarity(
                dataset['smiles1'].to_list(),
                dataset['smiles2'].to_list(),
                similarity_metrics = similarity_metrics
            )
        ], axis=1)
        statistic_tables = pd.DataFrame(    
            columns = statistics_dict['binary'], 
            index = similarity_metrics+['ECFP4', 'GeminiMol', 'AtomPairs', 'MACCS']
        )
        for metrics in similarity_metrics+['ECFP4', 'GeminiMol', 'AtomPairs', 'MACCS']:
            dataset.sort_values(
                metrics, 
                ascending = False, 
                inplace = True,
                ignore_index = True
            )
            y_pred = np.array(dataset[metrics].to_list())
            y_true = np.array(dataset['state'].to_list())
            statistic_results = {}
            for metric in statistics_dict['binary']:
                statistic_results[metric] = metric_functions[metric](y_true, y_pred)
            for statistics_metric, value in statistic_results.items():
                statistic_tables.loc[[metrics],[statistics_metric]] = value
        print(statistic_tables)
        return dataset, statistic_tables

if __name__ == '__main__':
    # check GPU
    print('CUDA available:', torch.cuda.is_available())  # Should be True
    print('CUDA capability:', torch.cuda.get_arch_list()) 
    print('GPU number:', torch.cuda.device_count())  # Should be > 0
    # read data and build dataset
    data_path = sys.argv[1]
    model_name = sys.argv[2]
    # set training params
    training_random_seed = 1207
    torch.manual_seed(training_random_seed)
    torch.cuda.manual_seed(training_random_seed) 
    torch.cuda.manual_seed_all(training_random_seed)
    ouroboros_model = Ouroboros(
        model_name,
        batch_size = 2048,
        predictor_info = {},
        generator = False
    )
    for benchmark_task in ['DUD-E', 'LIT-PCBA']:
        if os.path.exists(f'{model_name}/{benchmark_task}_results.csv'):
            continue
        else:
            benchmark_res, statistic_tables = benchmark_vs(
                ouroboros_model, 
                data_path = data_path,
                benchmark = benchmark_task,
                similarity_metrics = ['Cosine', 'Manhattan', 'Pearson']
            )
            benchmark_res.to_csv(f'{model_name}/{benchmark_task}_results.csv')
            with open(f'{model_name}/{benchmark_task}_statistics.pkl', "wb") as file:
                pickle.dump(statistic_tables, file)
    for benchmark_task in ['cyclization', 'hit2clinc', 'topological', 'activity_cliffs']:
        if os.path.exists(f'{model_name}/{benchmark_task}_results.csv'):
            continue
        else:
            dataset, benchmark_results = benchmark_scaffold_hopping(
                ouroboros_model, 
                data_path = data_path,
                benchmark = benchmark_task,
                similarity_metrics = ['Cosine', 'Manhattan', 'Pearson']
            )
            dataset.to_csv(f'{model_name}/{benchmark_task}_dataset.csv')
            benchmark_results.to_csv(f'{model_name}/{benchmark_task}_results.csv')
    del ouroboros_model
