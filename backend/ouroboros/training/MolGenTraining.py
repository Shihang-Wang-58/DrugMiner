import os
import sys
import gc
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from model.GeminiMol import GeminiMol
from model.MolecularGenerator import MolecularGenerator, vocabularies
from utils.chem import gen_standardize_smiles
import time
import json
import pickle
import torch.nn as nn
from random import sample, shuffle
from model.modules import (
    optimizers_dict, 
)
import concurrent.futures
from rdkit import Chem, DataStructs
import rdkit.Chem.rdFMCS as FMCS
from rdkit.Chem.rdMolDescriptors import GetHashedAtomPairFingerprintAsBitVect
import random
from rdkit import Chem
from rdkit.Chem import rdmolfiles
from utils.CustomChemicalSpace import CustomChemicalSpace, custom_rxn_list

class MolGenTrainer(GeminiMol):
    def __init__(
            self, 
            model_name = None, 
            batch_size = 512,
            random_samples = 4,
            generator_params = {
                "num_layers": 4,
                "num_heads": 4,
                "activation": 'GELU',
                "chemical_language": 'SMILES'
            },
        ):
        super().__init__(
            model_path = model_name, 
            batch_size = batch_size,
            cache = False
        )
        self.model_name = model_name
        self.random_samples = random_samples
        self.batch_size = batch_size - random_samples*13
        assert self.batch_size > 0, f"Error: {self.batch_size} must > {random_samples*13}."
        # init the Generator model
        if os.path.exists(f'{self.model_path}/Generator.pt'):
            generator_params = json.load(open(f'{self.model_path}/generator_config.json', 'r'))
            self.Generator = MolecularGenerator(
                    encoding_size = self.encoder_params['encoding_features'], 
                    vocab_dict = json.load(open(f'{self.model_path}/vocabularies.json', 'r')),
                    chemical_language = generator_params['chemical_language'],
                    params = {
                        "num_heads": generator_params['num_heads'],
                        "num_layers": generator_params['num_layers'],
                        "activation": generator_params['activation']
                    }
                )
            self.Generator.load_state_dict(torch.load(f'{self.model_path}/Generator.pt'))
        else:
            with open(f'{self.model_path}/generator_config.json', 'w', encoding='utf-8') as f:
                json.dump(generator_params, f, ensure_ascii=False, indent=4)
            with open(f'{self.model_path}/vocabularies.json', 'w', encoding='utf-8') as f:
                json.dump(
                    vocabularies[generator_params['chemical_language']], 
                    f, 
                    ensure_ascii=False, 
                    indent=4
                )
            self.Generator = MolecularGenerator(
                    encoding_size = self.encoder_params['encoding_features'], 
                    vocab_dict = vocabularies[generator_params['chemical_language']],
                    chemical_language = generator_params['chemical_language'],
                    params = {
                        "num_heads": generator_params['num_heads'],
                        "num_layers": generator_params['num_layers'],
                        "activation": generator_params['activation']
                    }
                )
        self.Generator.cuda()

    def assess_decode_smiles_(
        self, 
        decoded_smiles, 
        input_smiles, 
        mode = 'AtomPair', # MCS, AtomPair
    ):
        try:
            mol = Chem.MolFromSmiles(decoded_smiles)
            ref_mol = Chem.MolFromSmiles(input_smiles)
            if mode == 'AtomPair':
                similarity = DataStructs.FingerprintSimilarity(
                    GetHashedAtomPairFingerprintAsBitVect(mol), 
                    GetHashedAtomPairFingerprintAsBitVect(ref_mol), 
                )
            elif mode == 'MCS':
                similarity = FMCS.FindMCS(
                    [mol, ref_mol], 
                    ringMatchesRingOnly = False, 
                    atomCompare=(
                        FMCS.AtomCompare.CompareElements
                    )
                ).numBonds / ref_mol.GetNumBonds()
            return similarity
        except:
            return 0.0

    def assess_decode_smiles(
            self, 
            decoded_smiles, 
            input_smiles, 
        ):
        # calculate the validity and similarity
        with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
            similarities = list(executor.map(self.assess_decode_smiles_, decoded_smiles, input_smiles))
        return similarities

    def clean_smiles_list(self, input_sents):
        with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
            output_list = list(executor.map(gen_standardize_smiles, input_sents))
        return [item for item in output_list if item != 'smiles_unvaild' and len(item) > 1 ] 

    def generator_loss(
        self,
        smiles_list,
        mol_encoding,
        loss_func = 'SmoothL1', # L1, SmoothL1
    ):
        input_tensor, weights_dict = self.Generator.smiles2tensor(
            smiles_list, 
            return_weights = True
        )
        decoded_tensor = self.Generator.forward(
            input_tensor, mol_encoding
        )
        weights = torch.Tensor([
            weights_dict[idx.item()] for idx in input_tensor.view(-1).long()
        ]).view(input_tensor.size(0), input_tensor.size(1)).cuda()
        if loss_func == 'L1':
            recover_loss = nn.L1Loss(
                reduction = 'none',
            )(
                F.softmax(decoded_tensor, dim = -1),
                F.one_hot(
                    input_tensor[:, 1:], 
                    num_classes=len(self.Generator.token_dict)
                ).float(), 
            ) * weights[:, 1:].unsqueeze(-1)
        elif loss_func == 'SmoothL1':
            recover_loss = nn.SmoothL1Loss(
                reduction = 'none',
                beta = 0.3
            )(
                F.softmax(decoded_tensor, dim = -1),
                F.one_hot(
                    input_tensor[:, 1:], 
                    num_classes=len(self.Generator.token_dict)
                ).float(), 
            ) * weights[:, 1:].unsqueeze(-1)
        elif loss_func == 'MSE':
            recover_loss = nn.MSELoss(
                reduction = 'none',
            )(
                F.softmax(decoded_tensor, dim = -1),
                F.one_hot(
                    input_tensor[:, 1:], 
                    num_classes=len(self.Generator.token_dict)
                ).float(), 
            ) * weights[:, 1:].unsqueeze(-1)
        elif loss_func == 'CrossEntropy':
            recover_loss = nn.CrossEntropyLoss(
                reduction = 'none',
                ignore_index = self.Generator.pad_id,
                label_smoothing = 0.05
            )(
                decoded_tensor.transpose(1, 2), 
                input_tensor[:, 1:], 
            ) * weights[:, 1:]
        elif loss_func == 'HardCE':
            recover_loss = nn.CrossEntropyLoss(
                reduction = 'none',
                ignore_index = self.Generator.pad_id,
            )(
                decoded_tensor.transpose(1, 2), 
                input_tensor[:, 1:], 
            ) * weights[:, 1:]
        return torch.mean(recover_loss)

    def evaluate_generator(
            self, 
            smiles_list, 
    ):
        self.eval()
        with torch.no_grad():
            generated_smiles = []
            for start in range(0, len(smiles_list), self.batch_size):
                end = min(start + self.batch_size, len(smiles_list))
                current_input = smiles_list[start:end]
                total_features = self.encode(current_input)
                ## Mol Generator
                max_len = self.Generator.get_max_len(
                    current_input, 
                )
                generated_smiles += self.Generator.decoder(
                    total_features, 
                    smiles_len = max_len,
                    temperature = 0.00
                )
            gene_eva = pd.DataFrame(
                {
                    'generated_smiles': generated_smiles,
                    'original_smiles': smiles_list,
                    'similarity': self.assess_decode_smiles(generated_smiles, smiles_list)
                }
            )
            gene_eva.sort_values(
                'similarity',
                ascending = False,
                inplace = True
            )
        return gene_eva

    def validate(
        self,
        smiles
    ):
        gen_eva = self.evaluate_generator(smiles)
        print(gen_eva[['generated_smiles', 'similarity']])
        # scoring model
        print('NOTE: Model Validation......')
        print(f'Generator Similarity: {round(gen_eva["similarity"].mean(), 6)} ({len(gen_eva[gen_eva["similarity"]>=0.8])}/{len(gen_eva)} >=0.8).')

    def generate_random_peptide_smiles(self, sample_size=10, min_length=2, max_length=10):
        smiles_list = []
        for _ in range(sample_size):
            length = random.randint(min_length, max_length)
            peptide_seq = "".join(random.choices("ACDEFGHIKLMNPQRSTVWY", k=length))
            mol = rdmolfiles.MolFromSequence(peptide_seq)
            if mol:
                smiles = Chem.MolToSmiles(mol)
                smiles_list.append(smiles)
        return smiles_list

    def generate_random_smiles(self, sample_size=10):
        smiles_list = []
        smiles_list += self.generate_random_peptide_smiles(
            sample_size = sample_size, 
            min_length = 5, 
            max_length = 12
        )
        for css in self.custom_chemical_space:
            smiles_list += css(num_samples = sample_size)
        return smiles_list

    def fit(
        self, 
        train_set,
        val_set,
        loss_func = 'CrossEntropy',
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        warmup_factor = 0.1,
        num_warmup_steps = 4000,
        T_max = 2000, # setup consine LR params, lr = lr_max * 0.5 * (1 + cos( steps / T_max ))
        weight_decay = 0.01,
        patience = 100,
        bacth_group = 20,
        mini_epoch = 2000,
        length_cutoff = 72,
    ):
        # set up the early stop params
        best_score = self.evaluate_generator(val_set)['similarity'].mean()
        print(f"NOTE: The initial model score is {round(best_score, 4)}.")
        # Set up the optimizer
        optimizer = optimizers_dict[optim_type](
            [
                {'params': self.Generator.parameters(), 'lr': learning_rate}
            ],
            lr = learning_rate, 
            weight_decay = weight_decay
        )
        batch_id = 0       
        # Apply warm-up learning rate
        if num_warmup_steps > 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate * warmup_factor 
        # Set a counter to monitor the network reaching convergence
        counter = 0
        # training
        start = time.time()
        start_batch_id = batch_id
        print(f'NOTE: found train smiles set have {len(train_set["normal"]) // self.batch_size} batchs.')
        self.Generator.train()
        for i in range(0, len(train_set["normal"]), self.batch_size):
            optimizer.zero_grad()
            try:
                batch_list = train_set['normal'][i:i+self.batch_size] 
                random_list = self.generate_random_smiles(
                    sample_size = self.random_samples
                ) + sample(
                    train_set['short'], k=self.random_samples
                ) + sample(
                    train_set['long'], k=self.random_samples
                )
                short_smiles_list = [ 
                    smiles for smiles in batch_list + random_list
                    if len(smiles) <= length_cutoff and len(smiles) >= 6 
                ]
                long_smiles_list = [
                    smiles for smiles in batch_list + random_list
                    if len(smiles) > length_cutoff and len(smiles) <= 300
                ]
                mol_encoding = self.encode(short_smiles_list+long_smiles_list)
                loss = self.generator_loss(
                    short_smiles_list,
                    mol_encoding[:len(short_smiles_list)],
                    loss_func = loss_func
                ) + self.generator_loss(
                    long_smiles_list,
                    mol_encoding[len(short_smiles_list):],
                    loss_func = loss_func
                )
            except Exception as e:
                print(f'Batch {batch_id}, {e} {batch_list} failed to generate a batch.')
                continue
            batch_id += 1
            loss.backward()
            optimizer.step()
            if batch_id % bacth_group == 0:
                print(f"Batch {batch_id}, time {round((time.time()-start)/(batch_id-start_batch_id), 2)}, {self.Generator.chemical_language} Recovery: {round(loss.item(), 4)}")
            if batch_id % mini_epoch == 0:
                # Evaluation on validation set, if provided
                gen_eva = self.evaluate_generator(val_set)
                val_score = gen_eva['similarity'].mean()
                print(f'NOTE: Batch {batch_id}, Validation Similarity: {round(gen_eva["similarity"].mean(), 6)} ({len(gen_eva[gen_eva["similarity"]>=0.8])}/{len(gen_eva)} >=0.8), best score: {round(best_score, 4)}')
                self.Generator.train()
                model_score = val_score 
                if model_score > best_score:
                    if counter > 0:
                        counter -= 1
                    best_score = model_score
                    torch.save(self.Generator.state_dict(), f"{self.model_name}/Generator.pt")
                else:
                    counter += 1
                print(f"NOTE: Batch {batch_id}, Val Score: {round(val_score, 4)}, patience: {patience-counter}")
                if counter >= patience:
                    print("NOTE: The parameters was converged, stop training!")
                    break
                else:
                    print(f"NOTE: Save new checkpoint at {batch_id} with Val Score {round(val_score, 4)}!")
                empty_cache()
                gc.collect()
            if batch_id % bacth_group == 0:
                start = time.time()
                start_batch_id = batch_id
                # Set up the learning rate scheduler
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate * ( warmup_factor + (1 - warmup_factor)* ( batch_id / num_warmup_steps) ) if batch_id < num_warmup_steps else learning_rate * 0.01 * (1 + 99 * np.cos( (batch_id % T_max)/T_max))
        print(f"Training over! Evaluating on the validation set:")
        model_score = self.evaluate_generator(val_set)['similarity'].mean()
        if model_score > best_score:
            best_score = model_score
            torch.save(self.Generator.state_dict(), f"{self.model_name}/Generator.pt")
        print(f"Best Model Score: {best_score}")
        del optimizer
        empty_cache()
        gc.collect()
        self.Generator.load_state_dict(torch.load(f'{self.model_name}/Generator.pt'))

    def generate(
        self, 
        sampling_tensor, 
        smiles_len = 256,
        temperature = 0.10
    ):
        return self.Generator.decoder(
            sampling_tensor, 
            smiles_len=smiles_len, 
            temperature=temperature
        )

    def decode_molecules(
        self,
        sampling_tensor,
        target_lenght_list = [96, 128],
        temperature = 0.10
    ):
        self.eval()
        with torch.no_grad():
            output_list = []
            for smiles_len in target_lenght_list:
                for i in self.generate(
                    sampling_tensor, 
                    smiles_len=smiles_len, 
                    temperature=temperature
                ):
                    try:
                        mol = Chem.MolFromSmiles(i)
                        Chem.SanitizeMol(mol)
                        smiles = Chem.MolToSmiles(
                            mol, 
                            kekuleSmiles=False, 
                            doRandom=False, 
                            isomericSmiles=True
                        )
                        if len(smiles) > 1:
                            output_list.append(smiles)
                        else:
                            continue
                    except:
                        continue
        return list(set(output_list))

    def finetuning(
        self, 
        train_set,
        val_set,
        loss_func = 'CrossEntropy',
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        warmup_factor = 0.1,
        num_warmup_steps = 4000,
        T_max = 2000, # setup consine LR params, lr = lr_max * 0.5 * (1 + cos( steps / T_max ))
        weight_decay = 0.01,
        patience = 100,
        bacth_group = 20,
        mini_epoch = 2000,
        length_cutoff = 72,
    ):
        # set up the early stop params
        best_score = self.evaluate_generator(val_set)['similarity'].mean()
        print(f"NOTE: The initial model score is {round(best_score, 4)}.")
        # Set up the optimizer
        optimizer = optimizers_dict[optim_type](
            [
                {'params': self.Generator.parameters(), 'lr': learning_rate}
            ],
            lr = learning_rate, 
            weight_decay = weight_decay
        )
        batch_id = 0       
        # Apply warm-up learning rate
        if num_warmup_steps > 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate * warmup_factor 
        # Set a counter to monitor the network reaching convergence
        counter = 0
        # training
        start = time.time()
        start_batch_id = batch_id
        print(f'NOTE: found train smiles set have {len(train_set["normal"]) // self.batch_size} batchs.')
        self.Generator.train()
        for i in range(0, 30000, self.batch_size): # len(train_set["normal"])
            optimizer.zero_grad()
            try:
                batch_list = train_set['normal'][i:i+self.batch_size] 
                random_list = self.generate_random_smiles(
                    sample_size = self.random_samples
                ) 
                core_list = sample(
                    train_set['short'], k=self.random_samples
                ) + sample(
                    train_set['long'], k=self.random_samples
                )
                mol_encoding = self.encode(batch_list + random_list + core_list)
                smiles_list = self.decode_molecules(
                    mol_encoding,
                    target_lenght_list = [
                        length_cutoff + 48
                    ],
                    temperature = 0.4
                )
                short_smiles_list = [ 
                    smiles for smiles in smiles_list + core_list + batch_list
                    if len(smiles) <= length_cutoff and len(smiles) >= 6 
                ][:self.batch_size]
                long_smiles_list = [
                    smiles for smiles in smiles_list + core_list + batch_list
                    if len(smiles) > length_cutoff and len(smiles) <= 300
                ][:12]
                self.Generator.train()
                mol_encoding = self.encode(short_smiles_list+long_smiles_list)
                loss = self.generator_loss(
                    short_smiles_list,
                    mol_encoding[:len(short_smiles_list)],
                    loss_func = loss_func
                ) + self.generator_loss(
                    long_smiles_list,
                    mol_encoding[len(short_smiles_list):],
                    loss_func = loss_func
                )
            except Exception as e:
                print(f'Batch {batch_id}, {e} {batch_list} failed to generate a batch.')
                continue
            batch_id += 1
            loss.backward()
            optimizer.step()
            if batch_id % bacth_group == 0:
                print(f"Batch {batch_id}, time {round((time.time()-start)/(batch_id-start_batch_id), 2)}, {self.Generator.chemical_language} Recovery: {round(loss.item(), 4)}")
            if batch_id % mini_epoch == 0:
                # Evaluation on validation set, if provided
                gen_eva = self.evaluate_generator(val_set)
                val_score = gen_eva['similarity'].mean()
                print(f'NOTE: Batch {batch_id}, Validation Similarity: {round(gen_eva["similarity"].mean(), 6)} ({len(gen_eva[gen_eva["similarity"]>=0.8])}/{len(gen_eva)} >=0.8), best score: {round(best_score, 4)}')
                self.Generator.train()
                model_score = val_score 
                if model_score > best_score:
                    if counter > 0:
                        counter -= 1
                    best_score = model_score
                    torch.save(self.Generator.state_dict(), f"{self.model_name}/Generator.pt")
                else:
                    counter += 1
                print(f"NOTE: Batch {batch_id}, Val Score: {round(val_score, 4)}, patience: {patience-counter}")
                if counter >= patience:
                    print("NOTE: The parameters was converged, stop training!")
                    break
                else:
                    print(f"NOTE: Save new checkpoint at {batch_id} with Val Score {round(val_score, 4)}!")
                empty_cache()
                gc.collect()
            if batch_id % bacth_group == 0:
                start = time.time()
                start_batch_id = batch_id
                # Set up the learning rate scheduler
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate * ( warmup_factor + (1 - warmup_factor)* ( batch_id / num_warmup_steps) ) if batch_id < num_warmup_steps else learning_rate * 0.01 * (1 + 99 * np.cos( (batch_id % T_max)/T_max))
        print(f"Training over! Evaluating on the validation set:")
        model_score = self.evaluate_generator(val_set)['similarity'].mean()
        if model_score > best_score:
            best_score = model_score
            torch.save(self.Generator.state_dict(), f"{self.model_name}/Generator.pt")
        print(f"Best Model Score: {best_score}")
        del optimizer
        empty_cache()
        gc.collect()
        self.Generator.load_state_dict(torch.load(f'{self.model_name}/Generator.pt'))

    def training_pipeline(
        self, 
        smiles_set,
        loss_func = 'CrossEntropy',
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        weight_decay = 0.01,
        length_cutoff = 96,
    ):
        # basic setting
        torch.set_float32_matmul_precision('high')
        # Load the models and optimizer
        if optim_type not in optimizers_dict:
            print(f"Invalid optimizer type {optim_type}. Defaulting to AdamW.")
            optim_type = 'AdamW'
        self.custom_chemical_space = []
        for rxn_formula in custom_rxn_list:
            css = CustomChemicalSpace(
                    rxn_formula = rxn_formula,
                    reactants = smiles_set['Reactant'],
                )
            self.custom_chemical_space.append(css)
            
        ## set index
        short_smiles_list = []
        long_smiles_list = []
        core_smiles_list = self.clean_smiles_list(
            smiles_set['Diversity'] + smiles_set['Macrocycles'] + smiles_set['Reactant']
        ) 
        long_smiles_list += [smiles for smiles in core_smiles_list if len(smiles) > length_cutoff]
        short_smiles_list += [smiles for smiles in core_smiles_list if len(smiles) <= length_cutoff]
        print(f"Number of long (> {length_cutoff}) smiles: {len(long_smiles_list)}")
        print(f"Number of short (<= {length_cutoff}) smiles: {len(short_smiles_list)}")
        train_smiles_dict = {
            'long': long_smiles_list[256:],
            'short': short_smiles_list[256:],
            'normal': smiles_set['REAL'] + smiles_set['Commercial'][256:],
        }
        with open(f"{self.model_name}/TrainingSet.pkl", "wb") as file:
            pickle.dump(train_smiles_dict, file)
        val_smiles = short_smiles_list[:128] + long_smiles_list[:128] + smiles_set['Commercial'][:128]
        val_smiles = [ smiles for smiles in val_smiles if len(smiles) >= 6 and len(smiles) <= 300 ]
        test_smiles = short_smiles_list[128:256] + long_smiles_list[128:256] + smiles_set['Commercial'][128:256]
        test_smiles = [ smiles for smiles in test_smiles if len(smiles) >= 6 and len(smiles) <= 300 ]
        with open(f"{self.model_name}/ValidationSet.pkl", "wb") as file:
            pickle.dump(val_smiles, file)
        with open(f"{self.model_name}/TestSet.pkl", "wb") as file:
            pickle.dump(test_smiles, file)
        self.Encoder.update_library(val_smiles)
        # set up the early stop params
        self.validate(val_smiles)
        print(f'NOTE: fit starting......')
        self.fit(
            train_smiles_dict,
            val_smiles,
            loss_func = loss_func,
            learning_rate = learning_rate, 
            optim_type = optim_type,
            weight_decay = weight_decay,
            warmup_factor = 0.1,
            num_warmup_steps = 10000,
            T_max = 10000,
            patience = 100,
            length_cutoff = length_cutoff,
            bacth_group = 10,
            mini_epoch = 2000,
        )
        self.validate(test_smiles)
        print(f'NOTE: finetuning starting......') # finetuning dosen't work now
        self.finetuning(
            train_smiles_dict,
            val_smiles,
            loss_func = loss_func,
            learning_rate = 1.0e-5, 
            optim_type = optim_type,
            weight_decay = weight_decay,
            warmup_factor = 0.1,
            num_warmup_steps = 10000,
            T_max = 5000,
            patience = 100,
            length_cutoff = length_cutoff,
            bacth_group = 10,
            mini_epoch = 1000,
        )
        self.validate(test_smiles)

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
    model_name = sys.argv[2]
    loss_func = str(sys.argv[3])
    chemical_language = str(sys.argv[4])
    if loss_func == "" or loss_func is None:
        loss_func = 'CrossEntropy'
    ##### initial a GeminiMol model  
    if 'H100' in torch.cuda.get_device_name(0):
        generator_params = {
            "num_layers": 8,
            "num_heads": 32,
            "activation": 'SiLU',
            "chemical_language": chemical_language # SELFIES, SMILES
        }
        batch_size = 144
    elif 'L40' in torch.cuda.get_device_name(0):
        generator_params = {
            "num_layers": 4,
            "num_heads": 32,
            "activation": 'SiLU',
            "chemical_language": chemical_language # SELFIES, SMILES
        }
        batch_size = 144
    elif 'A100' in torch.cuda.get_device_name(0):
        generator_params = {
            "num_layers": 4,
            "num_heads": 32,
            "activation": 'SiLU',
            "chemical_language": chemical_language # SELFIES, SMILES
        }
        batch_size = 128
    else:
        generator_params = {
            "num_layers": 4,
            "num_heads": 16,
            "activation": 'SiLU',
            "chemical_language": chemical_language # SELFIES, SMILES
        }
        batch_size = 128
    ouroboros_model = MolGenTrainer(
        model_name = model_name, 
        batch_size = batch_size,
        random_samples = 4,
        generator_params = generator_params
    )
    # read molecular structure data
    diversity_smiles = pd.read_csv(f"{data_path}/diversity_smiles.csv")
    commercial_smiles = pd.read_csv(f"{data_path}/commercial_smiles.csv")
    real_smiles = pd.read_csv(f"{data_path}/Enamine_REAL_9M.csv")
    reactant_smiles = pd.read_csv(f"{data_path}/reactant_library.csv")
    macrocycles_smiles = pd.read_csv(f"{data_path}/macrocycles_smiles.csv")
    # data process
    print('Commercial SMILES Set: Number=', len(commercial_smiles))
    print('REAL SMILES Set: Number=', len(real_smiles))
    print('Diversity SMILES Set: Number=', len(diversity_smiles))
    print('Reactant SMILES Set: Number=', len(reactant_smiles)) 
    print('Macrocycles SMILES Set: Number=', len(macrocycles_smiles))
    print(f"NOTE: Training {model_name} ...")
    # training 
    ouroboros_model.training_pipeline(
        smiles_set = {
            'Diversity': diversity_smiles.sample(
                frac=1, random_state = training_random_seed
            )['SMILES'].to_list(),
            'Macrocycles': macrocycles_smiles.sample(
                frac=1, random_state = training_random_seed
            )['SMILES'].to_list(),
            'Reactant': reactant_smiles.sample(
                frac=1, random_state = training_random_seed
            )['SMILES'].to_list(),
            'Commercial': commercial_smiles.sample(
                frac=1, random_state = training_random_seed
            )['SMILES'].to_list(),
            'REAL': real_smiles.sample(
                frac=1, random_state = training_random_seed
            )['SMILES'].to_list()
        },
        loss_func = loss_func,
        learning_rate = 1.0e-4, 
        optim_type = 'AdamW',
        weight_decay = 0.01,
        length_cutoff = 80
    )  

    





