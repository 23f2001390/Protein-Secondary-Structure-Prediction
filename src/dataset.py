
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
import random
import pandas as pd
import os
from .config import CFG

# Vocabularies
AA_VOCAB = {char: idx for idx, char in enumerate("_ACDEFGHIKLMNPQRSTVWY*")} 
SST8_VOCAB = {char: idx for idx, char in enumerate("_HGIEBTSC")}
SST8_INV = {idx: char for char, idx in SST8_VOCAB.items()}
SST3_VOCAB = {char: idx for idx, char in enumerate("_HEC")}
SST3_INV = {idx: char for char, idx in SST3_VOCAB.items()}

class ProteinDataset(Dataset):
    def __init__(self, df, max_len, is_test=False, augment=False):
        self.df = df
        self.max_len = max_len
        self.is_test = is_test
        self.augment = augment and not is_test

    def __len__(self):
        return len(self.df)

    def _encode_seq(self, seq, vocab):
        encoded = [vocab.get(c, 0) for c in seq]

        if self.is_test:
            if len(encoded) < self.max_len:
                encoded = encoded + [0] * (self.max_len - len(encoded))
        else:
            if len(encoded) > self.max_len:
                encoded = encoded[:self.max_len]
            else:
                encoded = encoded + [0] * (self.max_len - len(encoded))

        return torch.tensor(encoded, dtype=torch.long)

    def _augment_sequence(self, seq, sst8, sst3):
        if not self.augment or random.random() > 0.3:
            return seq, sst8, sst3

        if len(seq) > int(self.max_len * 0.6) and random.random() > 0.5:
            # Random crop
            crop_start = random.randint(0, min(50, len(seq) - int(self.max_len * 0.5)))
            seq = seq[crop_start:]
            sst8 = sst8[crop_start:]
            sst3 = sst3[crop_start:]

        return seq, sst8, sst3

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.is_test:
            seq_tensor = self._encode_seq(row['seq'], AA_VOCAB)
            original_len = len(row['seq'])
            return seq_tensor, row['id'], original_len

        seq, sst8, sst3 = self._augment_sequence(row['seq'], row['sst8'], row['sst3'])

        seq_tensor = self._encode_seq(seq, AA_VOCAB)
        sst8_tensor = self._encode_seq(sst8, SST8_VOCAB)
        sst3_tensor = self._encode_seq(sst3, SST3_VOCAB)
        return seq_tensor, sst8_tensor, sst3_tensor

class ProteinDataModule(pl.LightningDataModule):
    def __init__(self, train_path=None, test_path=None, batch_size=64, max_len=256):
        super().__init__()
        self.train_path = train_path
        self.test_path = test_path
        self.batch_size = batch_size
        self.max_len = max_len

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            if self.train_path and os.path.exists(self.train_path):
                df = pd.read_csv(self.train_path)
                # Filter valid sequences
                df = df[df['seq'].apply(lambda x: all(c in AA_VOCAB for c in x))]
                train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
                self.train_ds = ProteinDataset(train_df, self.max_len, augment=CFG.USE_AUGMENTATION)
                self.val_ds = ProteinDataset(val_df, self.max_len, augment=False)
            else:
                print("Warning: Train path not found or not provided.")

        if stage == 'predict':
            if self.test_path and os.path.exists(self.test_path):
                test_df = pd.read_csv(self.test_path)
                self.test_ds = ProteinDataset(test_df, self.max_len, is_test=True)

    def train_dataloader(self):
        # num_workers=0 to avoid Windows issues
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, num_workers=0)

    def collate_fn_test(self, batch):
        sequences, ids, original_lengths = zip(*batch)
        max_batch_len = max(len(s) for s in sequences)
        padded_sequences = torch.zeros(len(sequences), max_batch_len, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences, list(ids), torch.tensor(original_lengths)

    def predict_dataloader(self):
        return DataLoader(self.test_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=self.collate_fn_test)
