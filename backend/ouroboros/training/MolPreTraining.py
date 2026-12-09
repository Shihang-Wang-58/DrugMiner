import os
import sys
import gc
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import torch
import numpy as np
import pandas as pd
from model.GeminiMol import GeminiMol
from utils.chem import gen_standardize_smiles, is_valid_smiles
from utils.metrics import metric_functions
import time
import json
import shutil
import torch.nn as nn
from random import sample
from model.modules import (
    activation_dict, 
    optimizers_dict, 
    BatchNormNd,
)
import concurrent.futures
from rdkit import Chem

class ContrastDecoder(nn.Module):
    def __init__(self, 
        feature_dim = 1024,
        dense_dim = 128,
        output_dim = 1,
        activation = "SiLU", 
        dropout_rate = 0.5,
        tracks_num = 6
    ):
        super(ContrastDecoder, self).__init__()
        self.dropout = nn.Dropout(p = dropout_rate)
        self.ref_projection = nn.Linear(feature_dim, feature_dim * tracks_num, bias = True)
        self.query_projection = nn.Linear(feature_dim, feature_dim * tracks_num, bias = True)
        self.predictor = nn.Sequential(
            BatchNormNd(feature_dim * tracks_num),
            activation_dict[activation],
            nn.Linear(feature_dim * tracks_num, dense_dim, bias = True),
            BatchNormNd(dense_dim),
            activation_dict[activation],
            nn.Linear(dense_dim, dense_dim, bias = True),
            activation_dict[activation],
            nn.Linear(dense_dim, dense_dim, bias = True),
            activation_dict[activation],
            nn.Linear(dense_dim, output_dim, bias = True),
        )
        self.ref_projection.cuda()
        self.query_projection.cuda()
        self.dropout.cuda()
        self.predictor.cuda()
    
    @torch.compile
    def forward(self, features):
        mol_feat_1, mol_feat_2 = torch.chunk(features, 2, dim=-1)
        dropout_mol_1, dropout_mol_2 = self.dropout(mol_feat_1), self.dropout(mol_feat_2)
        linear_mol_1, linear_mol_2 = self.query_projection(dropout_mol_1), self.ref_projection(dropout_mol_2)
        return self.predictor(linear_mol_1 + linear_mol_2)

class MolPreTrainer(GeminiMol):
    def __init__(
            self, 
            model_name = None, 
            batch_size = 512,
            mask_label_list = [
                "ECFP4_Tanimoto",
                "AtomPairs_Tversky",
                "MACCS_Tanimoto",
                "CSS_T1", # "CSS_0.14806",
                "CSS_T2", # "CSS_0.5060",
                "CSS_T3", # "CSS_0.88836",
                "CSS_T4", # "CSS_1.4806",
            ], 
            encoder_params = {
                "num_layers": 4,
                "encoding_features": 2048,
            },
            pooling_params = {
                "projector": "LeakyReLU",
            },
            contrastive_params = {
                "activation": 'SiLU',
                "dense_dim": 256,
            },
            flooding = 0.01
        ):
        super().__init__(
            model_path = model_name, 
            batch_size = batch_size,
            encoder_params = encoder_params,
            pooling_params = pooling_params,
            cache = False
        )
        self.model_name = model_name
        self.flooding = flooding
        # init the Contrastor model
        self.raw_labels = [
            "ECFP4_Tanimoto",
            "AtomPairs_Tversky",
            "MACCS_Tanimoto",
            "CSS_T1", # "CSS_0.14806",
            "CSS_T2", # "CSS_0.5060",
            "CSS_T3", # "CSS_0.88836",
            "CSS_T4", # "CSS_1.4806",
        ]
        self.advanced_labels = [
            "CSS_Deviation",
            "CSS_DIFF",
            "CSS_Mean",
        ]
        self.all_label_list = [i for i in self.raw_labels + self.advanced_labels if i not in mask_label_list]
        self.raw_label_list = [i for i in self.raw_labels if i not in mask_label_list]
        self.bool_tensor = {
            '2D': torch.tensor(
                [ True if score in [
                    "ECFP4_Tanimoto",
                    "AtomPairs_Tversky",
                    "MACCS_Tanimoto"
                ] else False for score in self.raw_labels ]
            ).cuda(),
            '3D': torch.tensor(
                [ True if score in [
                    "CSS_T1", # "CSS_0.14806",
                    "CSS_T2", # "CSS_0.5060",
                    "CSS_T3", # "CSS_0.88836",
                    "CSS_T4", # "CSS_1.4806",
                ] else False for score in self.raw_labels ]
            ).cuda(),
            'raw': torch.tensor(
                [ False if score in mask_label_list else True for score in self.raw_labels ]
            ).cuda(),
            'all': torch.tensor(
                [ False if score in mask_label_list else True for score in self.raw_labels + self.advanced_labels ]
            ).cuda(),
        }
        self.Contrastor = nn.ModuleDict()
        if os.path.exists(f'{self.model_name}/Contrastor.pt'):
            contrastive_params = json.load(open(f'{self.model_name}/contrastive_config.json', 'r'))
            for name in self.all_label_list:
                self.Contrastor[name] = ContrastDecoder(
                    feature_dim = self.encoder_params['encoding_features'],
                    output_dim = 1,
                    **contrastive_params
                )
            self.Contrastor.load_state_dict(torch.load(f'{model_name}/Contrastor.pt'))
        else:
            with open(f'{self.model_name}/contrastive_config.json', 'w', encoding='utf-8') as f:
                json.dump(contrastive_params, f, ensure_ascii=False, indent=4)
            for name in self.all_label_list:
                self.Contrastor[name] = ContrastDecoder(
                    feature_dim = self.encoder_params['encoding_features'],
                    output_dim = 1,
                    **contrastive_params
                )
        self.Contrastor.cuda()
        # init the projector model
        if os.path.exists(f'{self.model_name}/Projector.pt'):
            self.projector = torch.compile(
                nn.Sequential(
                    nn.Dropout(p = 0.3),
                    nn.Linear(
                        self.encoder_params['encoding_features'], 
                        12288,
                    ),
                    nn.SiLU(),
                )
            )
            self.projector.load_state_dict(torch.load(f'{model_name}/Projector.pt'))
        else:
            self.projector = torch.compile(
                nn.Sequential(
                    nn.Dropout(p = 0.3),
                    nn.Linear(
                        self.encoder_params['encoding_features'], 
                        12288,
                    ),
                    nn.SiLU(),
                )
            )
        self.projector.cuda()
        self.combineFP_dict = {}

    def smiles2combineFP_(self, smiles):
        if smiles not in self.combineFP_dict.keys():
            mol = Chem.MolFromSmiles(smiles)
            self.combineFP_dict[smiles] = Chem.rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol
            ).ToList() + Chem.rdMolDescriptors.GetHashedTopologicalTorsionFingerprint(
                mol
            ).ToList() + Chem.rdMolDescriptors.GetHashedMorganFingerprint(
                mol, radius = 2, nBits = 2048
            ).ToList() + Chem.rdMolDescriptors.GetHashedMorganFingerprint(
                mol, radius = 3, nBits = 2048, useFeatures = True
            ).ToList() + Chem.rdmolops.LayeredFingerprint(
                mol
            ).ToList() + Chem.rdmolops.PatternFingerprint(
                mol
            ).ToList()
        return self.combineFP_dict[smiles]
    
    def smiles2combineFP(self, input_sents):
        with concurrent.futures.ThreadPoolExecutor(max_workers=23) as executor:
            combineFP_list = list(executor.map(self.smiles2combineFP_, input_sents))
        return combineFP_list 

    def clean_smiles_list(self, input_sents):
        with concurrent.futures.ThreadPoolExecutor(max_workers=23) as executor:
            output_list = list(executor.map(gen_standardize_smiles, input_sents))
        return [item for item in output_list if item != 'smiles_unvaild' and len(item) > 1 ] 

    def reshape_features(
        self,
        features_1, 
        features_2,
    ):
        features_1_expanded = features_1.unsqueeze(1).expand(-1, features_2.shape[0], -1)
        features_2_expanded = features_2.unsqueeze(0).expand(features_1.shape[0], -1, -1)
        combined_features = torch.cat([features_1_expanded, features_2_expanded], dim=-1)
        return combined_features

    def contrastive_loss(
        self,
        combined_features, 
        raw_matrix,
    ):
        matrix_3d = raw_matrix[:, :, self.bool_tensor['3D']]
        mean_3d = torch.mean(matrix_3d, dim = -1).unsqueeze(-1)
        label_matrix = [raw_matrix[:, :, self.bool_tensor['raw']]]
        pred_matrix = []
        for name in self.all_label_list:
            pred_matrix += [self.Contrastor[name](combined_features)]
            if name == 'CSS_Deviation':
                label_matrix += [matrix_3d[:, :, -1].unsqueeze(-1) - matrix_3d[:, :, 0].unsqueeze(-1)]
            elif name == 'CSS_DIFF':
                label_matrix += [matrix_3d[:, :, -1].unsqueeze(-1) - matrix_3d[:, :, 1].unsqueeze(-1)]
            elif name == 'CSS_Mean':
                label_matrix += [mean_3d]
        label_matrix = torch.cat(label_matrix, dim = -1)
        pred_matrix = torch.cat(pred_matrix, dim = -1)
        return nn.SmoothL1Loss(
            reduction = 'mean',
            beta = self.flooding
        )(
            pred_matrix, 
            label_matrix
        )
        
    def projector_loss(
        self,
        smiles_list,
        mol_encoding,
        loss_func = 'SmoothL1', # L1, SmoothL1
    ):
        if loss_func == 'SmoothL1':
            return nn.SmoothL1Loss(
                reduction = 'mean',
                beta = 0.2
            )(
                self.projector(mol_encoding), 
                torch.tensor(
                    self.smiles2combineFP(smiles_list), 
                    dtype=torch.float32
                ).cuda(), 
            )
        elif loss_func == 'L1':
            return nn.L1Loss(
                reduction = 'mean'
            )(
                self.projector(mol_encoding), 
                torch.tensor(
                    self.smiles2combineFP(smiles_list), 
                    dtype=torch.float32
                ).cuda(), 
            )
        elif loss_func == 'MSE':
            return nn.MSELoss(
                reduction = 'mean'
            )(
                self.projector(mol_encoding), 
                torch.tensor(
                    self.smiles2combineFP(smiles_list), 
                    dtype=torch.float32
                ).cuda(), 
            )

    def evaluate_contrastor(
            self, 
            matrix, 
    ):
        self.eval()
        smiles_1 = matrix.index.tolist()
        smiles_2 = matrix.columns.tolist()
        with torch.no_grad():
            ## matrix loss
            combined_features = self.reshape_features(
                self.encode(smiles_1),
                self.encode(smiles_2),
            )
            ## Contrastor
            pred_matrix = []
            for name in self.raw_label_list:
                pred_matrix += [self.Contrastor[name](combined_features)]
            pred_matrix = torch.cat(pred_matrix, dim = -1)
            similarites = pred_matrix.view(
                len(smiles_1) * len(smiles_2), 
                len(self.raw_label_list)
            )
            similarites = similarites.cpu().detach().numpy()
            pred_values = pd.DataFrame(similarites)
            pred_values.columns = self.raw_label_list
            raw_table = pd.DataFrame(
                torch.tensor(
                    np.array(matrix.values.tolist()), 
                    dtype=torch.float32
                ).cuda()[:, :, self.bool_tensor['raw']].cpu().numpy().reshape(-1, len(self.raw_label_list))
            )
            raw_table.columns = self.raw_label_list
            pred_eva = pd.DataFrame(index=self.raw_label_list, columns=["RMSE","PEARSONR","SPEARMANR"])
            for label_name in self.raw_label_list:
                pred_score = pred_values[label_name].tolist()
                true_score = raw_table[label_name].tolist()
                pred_eva.loc[[label_name],['RMSE']] = round(
                    metric_functions['RMSE'](true_score, pred_score), 6
                )
                pred_eva.loc[[label_name],['PEARSONR']] = round(
                    metric_functions['PEARSONR'](true_score, pred_score), 6
                )
                pred_eva.loc[[label_name],['SPEARMANR']] = round(
                    metric_functions['SPEARMANR'](true_score, pred_score), 6
                )
        return pred_eva

    def evaluate_projector(
            self,
            smiles_list      
    ):
        self.eval()
        pred_recover = pd.DataFrame(index=smiles_list, columns=["AUPRC","ACC","AUROC"])
        with torch.no_grad():
            for start in range(0, len(smiles_list), self.batch_size * 2):
                end = min(start + self.batch_size * 2, len(smiles_list))
                current_input = smiles_list[start:end]
                features = self.encode(current_input)
                combineFP = np.array(self.smiles2combineFP(current_input), dtype=np.bool_)
                pred_combineFP = self.projector(features).cpu().detach().numpy()
                for i in range(len(current_input)):
                    for m in ["AUPRC","ACC","AUROC"]:
                        pred_recover.loc[[current_input[i]],[m]] = round(
                            metric_functions[m](combineFP[i], pred_combineFP[i]), 6
                        )
        return pred_recover 

    def finetuning(
        self, 
        train_set, 
        val_set,
        val_smiles,
        loss_func = 'SmoothL1',
        max_rounds = 2000,
        sample_size = [ 32, 32 ],
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        T_max = 2000, # setup consine LR params, lr = lr_max * 0.5 * (1 + cos( steps / T_max ))
        weight_decay = 0.01,
        patience = 10,
        frozen_steps = 0,
        temperature = 0.1,
        bacth_group = 10,
        mini_epoch = 250
    ):
        # set up the early stop params
        best_score = self.evaluate_contrastor(
                val_set
            )["SPEARMANR"].mean() / temperature + self.evaluate_projector(
                val_smiles
            )["AUPRC"].mean()
        print(f"NOTE: The initial model score is {round(best_score, 4)}.")
        # Set up the optimizer
        optimizer = optimizers_dict[optim_type](
            [
                {'params': self.projector.parameters(), 'lr': learning_rate, 'name': 'projector'},
                {'params': self.Contrastor.parameters(), 'lr': learning_rate, 'name': 'Contrastor'},
                
            ],
            lr = learning_rate, 
            weight_decay = weight_decay
        )
        batch_id = 0       
        # Set a counter to monitor the network reaching convergence
        counter = 0
        # training
        start_time = time.time()
        start_batch_id = batch_id
        self.projector.train()
        self.Contrastor.train()
        finetuning_query = list(set(self.query_smiles_list) - set(val_smiles))
        for i in range(max_rounds):
            if batch_id == frozen_steps:
                optimizer.add_param_group(
                    {'params': self.Encoder.parameters(), 'lr': learning_rate * temperature, 'name': 'Encoder'}
                )
                self.Encoder.train()
                optimizer.add_param_group(
                    {'params': self.pooling.parameters(), 'lr': learning_rate * temperature, 'name': 'pooling'},
                )
                self.pooling.train()
            smiles_1 = sample(finetuning_query, k=sample_size[0])
            smiles_2 = sample(self.ref_smiles_list, k=sample_size[1])
            optimizer.zero_grad()
            smiles_list = smiles_1+smiles_2
            feat_list = []
            for start in range(0, len(smiles_list), self.batch_size):
                end = min(start + self.batch_size, len(smiles_list))
                current_input = smiles_list[start:end]
                feat_list += [self.encode(current_input)]
            mol_encoding = torch.cat(feat_list, dim = 0)
            batch_id += 1
            ## projector loss
            projector_loss = self.projector_loss(
                smiles_1,
                mol_encoding[:len(smiles_1)],
                loss_func = loss_func
            )
            ## matrix loss
            combined_features = self.reshape_features(
                mol_encoding[:len(smiles_1)],
                mol_encoding[len(smiles_1):], 
            )
            raw_matrix = torch.tensor(
                np.array(train_set.loc[smiles_1, smiles_2].values.tolist()), 
                dtype=torch.float32
            ).cuda()
            matrix_loss = self.contrastive_loss(combined_features, raw_matrix)
            # total loss
            loss = (0.5 + projector_loss) * matrix_loss
            loss.backward()
            optimizer.step()
            if batch_id % bacth_group == 0:
                print(f"Batch {batch_id}, time {round((time.time()-start_time)/(batch_id-start_batch_id), 2)}, Similarity SmoothL1: {round(matrix_loss.item(), 4)}, CombineFP Recovery: {round(projector_loss.item(), 4)}.")
                gc.collect()
                torch.cuda.empty_cache()
            if batch_id % mini_epoch == 0:
                # Evaluation on validation set, if provided
                print(f"Batch {batch_id}, evaluate on the validation set:")
                contr_eva = self.evaluate_contrastor(val_set)
                projector_eva = self.evaluate_projector(val_smiles)
                val_score = contr_eva["SPEARMANR"].mean() / temperature + projector_eva["AUPRC"].mean()
                print(f'Validation Score: {round(val_score, 6)}, Contrastor SPEARMANR: {round(contr_eva["SPEARMANR"].mean(), 6)}, Projector AUPRC: {round(projector_eva["AUPRC"].mean(), 6)}, AUROC: {round(projector_eva["AUROC"].mean(), 6)}, ACC: {round(projector_eva["ACC"].mean(), 6)}.')
                self.projector.train()
                self.Contrastor.train()     
                if batch_id >= frozen_steps:
                    self.Encoder.train()
                    self.pooling.train()   
                if val_score > best_score:
                    if counter > 0:
                        counter -= 1
                    best_score = val_score
                    torch.save(self.Encoder.state_dict(), f"{self.model_name}/MolEncoder.pt")
                    torch.save(self.pooling.state_dict(), f"{self.model_name}/Pooling.pt")
                    torch.save(self.Contrastor.state_dict(), f"{self.model_name}/Contrastor.pt")
                    torch.save(self.projector.state_dict(), f"{self.model_name}/Projector.pt")
                else:
                    counter += 1
                print(f"Batch {batch_id}, Val Score: {round(val_score, 4)}, patience: {patience-counter}")
                if counter >= patience:
                    print("NOTE: The parameters was converged, stop training!")
                    break
                else:
                    print(f"NOTE: Save new checkpoint at {batch_id} with Val Score {round(val_score, 4)}!")
            if batch_id % 5 == 0:
                start_time = time.time()
                start_batch_id = batch_id
                # Set up the learning rate scheduler
                for param_group in optimizer.param_groups:
                    if param_group['name'] in ['projector', 'Contrastor']:
                        param_group['lr'] = learning_rate * 0.05 * (1 + 19 * np.cos( (batch_id % T_max)/T_max))
                    else:
                        param_group['lr'] = learning_rate * 0.05 * (1 + 19 * np.cos( (batch_id % T_max)/T_max)) 
        del optimizer
        torch.cuda.empty_cache()
        gc.collect()
        self.Encoder.load_state_dict(torch.load(f'{self.model_name}/MolEncoder.pt'))
        self.pooling.load_state_dict(torch.load(f'{self.model_name}/Pooling.pt'))
        self.Contrastor.load_state_dict(torch.load(f'{self.model_name}/Contrastor.pt'))
        self.projector.load_state_dict(torch.load(f'{self.model_name}/Projector.pt'))

    def fit_contrastive(
        self, 
        train_set, 
        val_set,
        max_rounds = 100000,
        sample_size = [ 32, 32 ],
        learning_rate = 1.0e-4, 
        warmup_factor = 0.1,
        num_warmup_steps = 4000,
        T_max = 10000,
        optim_type = 'AdamW',
        weight_decay = 0.01,
        frozen_steps = 2000,
        patience = 10
    ):
        # Set up the optimizer
        optimizer = optimizers_dict[optim_type](
            [
                {'params': self.Contrastor.parameters(), 'lr': learning_rate, 'name': 'Contrastor'},
                {'params': self.pooling.parameters(), 'lr': learning_rate, 'name': 'pooling'},
            ],
            lr = learning_rate, 
            weight_decay = weight_decay
        )
        # set up the early stop params
        batch_id = 0    
        counter = 0
        # training
        start_time = time.time()
        start_batch_id = batch_id
        best_rmse = self.evaluate_contrastor(val_set)["RMSE"].mean()
        self.Contrastor.train()
        self.pooling.train()
        for _ in range(max_rounds):
            if batch_id == frozen_steps:
                optimizer.add_param_group(
                    {'params': self.Encoder.parameters(), 'lr': learning_rate * warmup_factor, 'name': 'Encoder'}
                )
                self.Encoder.train()
            smiles_1 = sample(self.query_smiles_list, k=sample_size[0])
            smiles_2 = sample(self.ref_smiles_list, k=sample_size[1])
            optimizer.zero_grad()
            batch_id += 1
            smiles_list = smiles_2+smiles_1
            feat_list = []
            for start in range(0, len(smiles_list), self.batch_size):
                end = min(start + self.batch_size, len(smiles_list))
                current_input = smiles_list[start:end]
                feat_list += [self.encode(current_input)]
            mol_encoding = torch.cat(feat_list, dim = 0)
            ## matrix loss
            combined_features = self.reshape_features(
                mol_encoding[len(smiles_2):], 
                mol_encoding[:len(smiles_2)],
            )
            raw_matrix = torch.tensor(
                np.array(train_set.loc[smiles_1, smiles_2].values.tolist()), 
                dtype=torch.float32
            ).cuda()
            loss = self.contrastive_loss(combined_features, raw_matrix)
            # total loss
            loss.backward()
            optimizer.step()
            if batch_id % 50 == 0:
                print(f"Batch {batch_id}, time {round((time.time()-start_time)/(batch_id-start_batch_id), 2)}, Similarity SmoothL1: {round(loss.item(), 4)}")
                gc.collect()
            if batch_id % 500 == 0:
                contr_eva = self.evaluate_contrastor(val_set)
                if batch_id >= frozen_steps:
                    self.Encoder.train()
                self.pooling.train()
                self.Contrastor.train()
                print(contr_eva)
                val_rmse = contr_eva["RMSE"].mean()
                if val_rmse < best_rmse:
                    if counter > 0:
                        counter -= 1
                    print('NOTE: save new checkpoint!')
                    torch.save(self.Encoder.state_dict(), f"{self.model_name}/MolEncoder.pt")
                    torch.save(self.pooling.state_dict(), f"{self.model_name}/Pooling.pt")
                    torch.save(self.Contrastor.state_dict(), f"{self.model_name}/Contrastor.pt")
                else:
                    counter += 1
                print(f'NOTE: val RMSE {val_rmse}, best RMSE {best_rmse}, patience: {patience-counter}.')
                if counter >= patience:
                    print("NOTE: The parameters was converged, stop training!")
                    break
                else:
                    print(f"NOTE: Save new checkpoint at {batch_id} with Val RMSE {round(val_rmse, 4)}!")
                best_rmse = val_rmse if val_rmse < best_rmse else best_rmse
            if batch_id % 5 == 0:
                # Set up the learning rate scheduler
                for param_group in optimizer.param_groups:
                    if param_group['name'] in ['Contrastor', 'pooling']:
                        param_group['lr'] = learning_rate * 0.05 * (1 + 19 * np.cos( (batch_id % T_max)/T_max))
                    else:
                        param_group['lr'] = learning_rate * ( warmup_factor + (1 - warmup_factor)* ( batch_id / num_warmup_steps) ) if batch_id < num_warmup_steps else learning_rate * 0.05 * (1 + 19 * np.cos( ((batch_id - frozen_steps) % T_max)/T_max))
                start_time = time.time()
                start_batch_id = batch_id
        del optimizer
        self.Encoder.load_state_dict(torch.load(f'{self.model_name}/MolEncoder.pt'))
        self.pooling.load_state_dict(torch.load(f'{self.model_name}/Pooling.pt'))
        self.Contrastor.load_state_dict(torch.load(f'{self.model_name}/Contrastor.pt'))

    def pretraining_pipeline(
        self, 
        train_set, 
        val_set,
        loss_func = 'SmoothL1',
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        weight_decay = 0.01,
        frozen_steps = 0
    ):
        # basic setting
        torch.set_float32_matmul_precision('high')
        # Load the models and optimizer
        if optim_type not in optimizers_dict:
            print(f"Invalid optimizer type {optim_type}. Defaulting to AdamW.")
            optim_type = 'AdamW'
        ## set index
        self.ref_smiles_list = [ x for x in train_set.columns.tolist() if is_valid_smiles(x)]
        self.query_smiles_list = [x for x in train_set.index.tolist() if is_valid_smiles(x)]
        self.Encoder.update_library(list(set(self.ref_smiles_list.copy()+self.query_smiles_list.copy())))
        val_smiles = list(set(self.query_smiles_list.copy()) - set(self.ref_smiles_list.copy()))
        print(f'NOTE: found {len(val_smiles)} unique query smiles, frist 512 will be used as validation set.')
        print(f'NOTE: contrastive learning starting......')
        self.fit_contrastive(
            train_set, 
            val_set,
            max_rounds = 120000, 
            sample_size = [512, 48], # [512, 48] for M1, M2-1, M2-2, and M2-3; [48, 512] for M2-4
            learning_rate = learning_rate, 
            optim_type = optim_type,
            weight_decay = weight_decay,
            patience = 50,
            warmup_factor = 0.01,
            num_warmup_steps = 20000,
            T_max = 10000,
            frozen_steps = frozen_steps
        )
        shutil.copytree(f'{self.model_name}', f'{self.model_name}_PreT')
        contr_eva = self.evaluate_contrastor(val_set)
        print(contr_eva)
        # scoring model
        print(f'NOTE: Model Validation after the contrastive learning ......')
        print(f'Contrastor SPEARMANR: {round(contr_eva["SPEARMANR"].mean(), 6)}.')
        print(f'NOTE: the final fine-tuning .....')
        self.finetuning(
            train_set, 
            val_set,
            val_smiles[:512],
            loss_func = loss_func,
            max_rounds = 2000,
            sample_size = [48, 256],
            learning_rate = learning_rate, 
            optim_type = optim_type,
            T_max = 2000,
            weight_decay = weight_decay,
            patience = 10,
            mini_epoch = 100,
            frozen_steps = 1000,
            temperature = 0.1,
        )
        contr_eva = self.evaluate_contrastor(val_set)
        print(contr_eva)
        projector_eva = self.evaluate_projector(val_smiles)
        print(projector_eva)
        # scoring model
        print('NOTE: Final Model Validation......')
        print(f'Contrastor SPEARMANR: {round(contr_eva["SPEARMANR"].mean(), 6)}')
        print(f'Projector AUPRC: {round(projector_eva["AUPRC"].mean(), 6)}, AUROC: {round(projector_eva["AUROC"].mean(), 6)}, ACC: {round(projector_eva["ACC"].mean(), 6)}.')

if __name__ == '__main__':
    # check GPU
    print('CUDA available:', torch.cuda.is_available())  # Should be True
    print('CUDA capability:', torch.cuda.get_arch_list()) 
    print('GPU number:', torch.cuda.device_count())  # Should be > 0
    # read data and build dataset
    data_path = sys.argv[1]
    # set training params
    training_random_seed = 1207
    torch.manual_seed(training_random_seed)
    torch.cuda.manual_seed(training_random_seed) 
    torch.cuda.manual_seed_all(training_random_seed)
    poolor = sys.argv[2].split(':')[0]
    gnn_layers = int(sys.argv[2].split(':')[1])
    encoding_features = int(sys.argv[2].split(':')[2])
    activation = sys.argv[2].split(':')[3]
    dense_dim = int(sys.argv[2].split(':')[4])
    dropout_rate = float(sys.argv[2].split(':')[5])
    tracks_num = int(sys.argv[2].split(':')[6])
    loss_func = str(sys.argv[3])
    model_name = sys.argv[4]
    mask_label_list = str(sys.argv[5]).split(',')
    optim = sys.argv[6]
    flooding = float(sys.argv[7])
    ##### initial a GeminiMol model  
    encoder_config = {
        "num_layers": gnn_layers,
        "encoding_features": encoding_features,
    }
    pooling_config = {
        "projector": poolor,
    }
    contrastive_config = {
        "activation": activation,
        "dense_dim": dense_dim,
        "dropout_rate": dropout_rate,
        "tracks_num": tracks_num
    }
    ouroboros_model = MolPreTrainer(
        model_name = model_name, 
        batch_size = 256,
        encoder_params = encoder_config,
        pooling_params = pooling_config,
        mask_label_list = mask_label_list,
        contrastive_params = contrastive_config,
        flooding = flooding
    )
    if not os.path.exists(f'{model_name}/Contrastor.pt'):
        # read data and build dataset
        train_set = pd.read_parquet(f'{data_path}/SimDATA_train.parquet')
        valid_set = pd.read_parquet(f'{data_path}/SimDATA_valid.parquet')
        test_set = pd.read_parquet(f'{data_path}/SimDATA_test.parquet')
        # data process
        print('Training Set: Number=', train_set.shape)
        print('Validation Set: Number=', valid_set.shape)
        print('Test Set: Number=', test_set.shape)
        print(f"NOTE: Training {model_name} ...")
        # training 
        ouroboros_model.pretraining_pipeline(
            train_set = train_set,  
            val_set = valid_set, 
            loss_func = loss_func,
            learning_rate = 3.0e-5,
            optim_type = optim,
            weight_decay = 0.01 if optim in ['AdamW', 'L-AdamW', 'AdamW-B2-D', 'AdamW-B2-DD'] else 0.0,
            frozen_steps = 10000 if os.path.exists(f'{model_name}/MolEncoder.pt') else 0
        )  
        # test best model
        print('======== Job Report ========')
        print('Contrastor performance on the validation set: ', model_name)
        pred_eva = ouroboros_model.evaluate_contrastor(valid_set)
        print(pred_eva)
        print('Contrastor performance on the testing set: ', model_name)
        pred_eva = ouroboros_model.evaluate_contrastor(test_set)
        print(pred_eva)
        pred_eva.to_csv(
            f'{model_name}/Contrastor_test_results.csv', 
            index=True, 
            header=True, 
            sep=','
        )
    








