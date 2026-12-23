### Author: Carole MILLOT
### This script builds a 3 layers MLP to estimate the precise age of a speaker. More information is available in the Chapter 9 of the PhD dissertation.
### Note : this script was debugged using ChatGPT-4o.

import io
import json
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from collections import defaultdict
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from lightning_utilities.core.imports import RequirementCache
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms


### Load data
train_data = pd.read_csv('trainData.csv')
test_data = pd.read_csv('testData.csv')
df_mae_spk_val = pd.DataFrame()
df_mae_spk_test = pd.DataFrame()
df_mae_spk_val.to_csv('results_val.csv',mode='w',index=False)
df_mae_spk_test.to_csv('results_test.csv',mode='w',index=False)


### Load files and prepare data
class VoxDataset(Dataset):
    def __init__(self, data:pd.DataFrame):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = "embeddings/"
        embPath = path + row.embed + ".pkl"
        with open(embPath, 'rb') as f:
            emb = pickle.load(f)
        temb = torch.tensor(emb, dtype=torch.float32)
        age = row.speaker_age_title_only
        tage = torch.tensor(age, dtype=torch.float32)
        nemb = row.embed

        return {
            "embed": temb,
            "age": tage,
            "speaker_id": row.VoxCeleb_ID,
            "embed_name": nemb
        }


### Split data into different sets
class VoxDataModule(pl.LightningDataModule):
    def __init__(self, train_data, test_data, batch_size, num_workers):
        super().__init__()

        self.train_data = train_data
        self.test_data = test_data
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            self.train_df, self.val_df = train_test_split(self.train_data, test_size = 0.1)
        elif stage == 'test':
            self.test_df = self.test_data

    def train_dataloader(self):
        return DataLoader(
            dataset=VoxDataset(self.train_df),
            batch_size=self.batch_size,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=VoxDataset(self.val_df),
            batch_size=self.batch_size,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=VoxDataset(self.test_df),
            batch_size=self.batch_size,
            num_workers=self.num_workers
        )


### Model
class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.layers(x)



### Details of each step
class MLPModelLight(pl.LightningModule):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.model = MLPModel(input_size, hidden_size, output_size)
        ### These lists will take the age predictions of the model, the age targets, and the speaker ID respectively
        self.val_preds = []
        self.val_targets = []
        self.val_spkID = []
        self.test_preds = []
        self.test_targets = []
        self.test_spkID = []
        self.test_emb_name = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x = batch['embed']
        y = batch['age']
        y_hat = self(x)
        y = y.view(-1,1)
        train_loss = F.mse_loss(y_hat, y)
        train_meanDist = torch.mean(torch.abs(y_hat-y))
        train_stdDist = torch.std(torch.abs(y_hat-y))
        ### We log loss as well as the mean age difference and std
        self.log('train_loss', train_loss)
        self.log('train_meanDist', train_meanDist)
        self.log('train_stdDist', train_stdDist)
        return train_loss

    def validation_step(self, batch, batch_idx):
        x = batch['embed']
        y = batch['age']
        z = batch['speaker_id']
        y_hat = self(x)
        y = y.view(-1,1)
        val_loss = F.mse_loss(y_hat, y)
        val_meanDist = torch.mean(torch.abs(y_hat-y))
        val_stdDist = torch.std(torch.abs(y_hat-y))
        ### We fill the lists with our predictions, targets and speaker IDs
        self.val_preds.append(y_hat.detach().cpu())
        self.val_targets.append(y.detach().cpu())
        self.val_spkID.append(z)
        self.log('val_loss', val_loss)
        self.log('val_meanDist', val_meanDist)
        self.log('val_stdDist', val_stdDist)
        return val_loss

    def on_validation_epoch_end(self):
        preds = torch.cat(self.val_preds).numpy()
        targets = torch.cat(self.val_targets).numpy()

        ### Here we compute the loss per age, then we can derive the MAE per age from it
        loss_by_age = defaultdict(list)
        for true, pred in zip(targets, preds):
            age = int(torch.round(torch.tensor(true)))
            loss = abs(torch.tensor(pred) - torch.tensor(true))
            loss_by_age[age].append(loss)

        avg_loss_by_age = {age: np.mean(torch.tensor(losses).numpy()) for age, losses in loss_by_age.items()}
        sorted_ages = sorted(avg_loss_by_age.keys())
        sorted_losses = [avg_loss_by_age[age] for age in sorted_ages]

        if self.logger:
            fig, ax = plt.subplots()
            ax.plot(sorted_ages, sorted_losses, marker='o')
            ax.set_xlabel('Age')
            ax.set_ylabel('Average MAE')
            ax.set_title('Val Per-Age MAE')
            ax.grid(True)
            self.logger.experiment.add_figure("Val Per-Age MAE", fig, self.current_epoch)
            plt.close(fig)

        ### We also compute std absolte error instead of mean absolute error
        std_loss_by_age = {age: np.std(torch.tensor(losses).numpy()) for age, losses in loss_by_age.items()}
        sorted_ages = sorted(std_loss_by_age.keys())
        sorted_losses = [std_loss_by_age[age] for age in sorted_ages]

        if self.logger:
            fig, ax = plt.subplots()
            ax.plot(sorted_ages, sorted_losses, marker='o')
            ax.set_xlabel('Age')
            ax.set_ylabel('Average STDAE')
            ax.set_title('Val Per-Age STDAE')
            ax.grid(True)
            self.logger.experiment.add_figure("Val Per-Age STDAE", fig, self.current_epoch)
            plt.close(fig)

    ### Redaction is very similar to validation_step
    def test_step(self, batch, batch_idx):
        x = batch['embed']
        y = batch['age']
        z = batch['speaker_id']
        a = batch['embed_name']
        y_hat = self(x)
        y = y.view(-1,1)
        test_loss = F.mse_loss(y_hat, y)
        test_meanDist = torch.mean(torch.abs(y_hat-y))
        test_stdDist = torch.std(torch.abs(y_hat-y))
        self.test_preds.append(y_hat.detach().cpu())
        self.test_targets.append(y.detach().cpu())
        self.test_spkID.append(z)
        self.test_emb_name.append(a)
        self.log('test_loss', test_loss)
        self.log('test_meanDist', test_meanDist)
        self.log('test_stdDist', test_stdDist)
        return test_loss

    ### Redaction is very similar to validation_epoch_end
    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds).numpy()
        targets = torch.cat(self.test_targets).numpy()

        df_mae_spk_test = pd.DataFrame(columns=['speaker_id'])
        for testListe in self.test_spkID:
            for item in testListe:
                df_mae_spk_test.loc[len(df_mae_spk_test)] = item
        df_mae_emb_test = pd.DataFrame(columns=['embed_name'])
        for testListe2 in df_mae_emb_test:
            for item2 in testListe2:
                df_mae_emb_test.loc[len(df_mae_emb_test)] = item2
        df_zip = pd.DataFrame(zip(preds, targets), columns = ['prediction', 'target'])
        df_mae_spk_test = df_mae_spk_test.join(df_zip)
        df_mae_spk_test = df_mae_spk_test.join(df_mae_emb_test)
        df_mae_spk_test.to_csv('results_test.csv',mode='w',index=False)

        df_mae_spk_test['abs_error'] = torch.abs(torch.tensor(df_mae_spk_test['prediction']) - torch.tensor(df_mae_spk_test['target']))
        mae_per_speaker_test = df_mae_spk_test.groupby('speaker_id')['abs_error'].mean().reset_index()
        mae_per_speaker_test.columns = ['speaker_id', 'mae']
        mae_per_speaker_test.to_csv('mae_per_speaker_test.csv',index=False)

        bins = np.arange(0, mae_per_speaker_test['mae'].max() + 1, 1)
        mae_per_speaker_test['mae_bin'] = pd.cut(mae_per_speaker_test['mae'], bins)
        mae_counts = mae_per_speaker_test['mae_bin'].value_counts().sort_index()

        if self.logger:
            fig_mae_test, ax = plt.subplots(figsize=(10, 6))
            mae_counts.plot(kind='bar', ax=ax)
            ax.set_xlabel('MAE (binned)')
            ax.set_ylabel('Number of Speakers')
            ax.set_title('Test Number of Speakers per MAE Bin')
            plt.tight_layout()
            self.logger.experiment.add_figure("Test Per-Speaker MAE", fig_mae_test, self.current_epoch)
            plt.close(fig_mae_test)

        self.test_preds.clear()
        self.test_targets.clear()

        loss_by_age = defaultdict(list)
        for true, pred in zip(targets, preds):
            age = int(torch.round(torch.tensor(true)))
            loss = abs(torch.tensor(pred) - torch.tensor(true))
            loss_by_age[age].append(loss)

        avg_loss_by_age = {age: np.mean(torch.tensor(losses).numpy()) for age, losses in loss_by_age.items()}
        sorted_ages = sorted(avg_loss_by_age.keys())
        sorted_losses = [avg_loss_by_age[age] for age in sorted_ages]

        if self.logger:
            fig, ax = plt.subplots()
            ax.plot(sorted_ages, sorted_losses, marker='o')
            ax.set_xlabel('Age')
            ax.set_ylabel('Average MAE')
            ax.set_title('Test Per-Age MAE')
            ax.grid(True)
            self.logger.experiment.add_figure("Test Per-Age MAE", fig, self.current_epoch)
            plt.close(fig)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        return optimizer





model = MLPModelLight(input_size=256, hidden_size=128, output_size=1)
datamodule = VoxDataModule(train_data, test_data, batch_size=32, num_workers=10)

logger = TensorBoardLogger('tb_logs', name='ageDetectionXp')
trainer = Trainer(
    max_epochs=60,
    logger=logger,
    accelerator='gpu',
    devices=1
)
trainer.fit(model=model, datamodule=datamodule)

trainer.test(model=model, datamodule=datamodule)
