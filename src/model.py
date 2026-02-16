
import torch
import torch.nn as nn
import pytorch_lightning as pl
from .config import CFG
from .dataset import AA_VOCAB, SST8_VOCAB, SST3_VOCAB

class SqueezeExcitation(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class Seq2SeqProteinModel(pl.LightningModule):
    def __init__(self, arch='hybrid', lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.arch = arch
        
        self.embedding = nn.Embedding(len(AA_VOCAB), CFG.EMBED_DIM, padding_idx=0)
        self.embed_dropout = nn.Dropout(CFG.EMBED_DROPOUT)
        if CFG.USE_LAYER_NORM:
            self.embed_ln = nn.LayerNorm(CFG.EMBED_DIM)
            
        self.cnn_block = None
        self.encoder_output_dim = CFG.HIDDEN_DIM * 2
        
        if arch == 'hybrid':
            self.cnn_block = nn.Sequential(
                nn.Conv1d(CFG.EMBED_DIM, CFG.HIDDEN_DIM, kernel_size=3, padding=1),
                nn.BatchNorm1d(CFG.HIDDEN_DIM),
                nn.GELU(),
                SqueezeExcitation(CFG.HIDDEN_DIM),
                nn.Conv1d(CFG.HIDDEN_DIM, CFG.HIDDEN_DIM, kernel_size=5, padding=2),
                nn.BatchNorm1d(CFG.HIDDEN_DIM),
                nn.GELU()
            )
            rnn_input = CFG.HIDDEN_DIM
        else:
            rnn_input = CFG.EMBED_DIM
        
        rnn_args = {
            'input_size': rnn_input,
            'hidden_size': CFG.HIDDEN_DIM, 
            'num_layers': CFG.NUM_LAYERS,
            'batch_first': True,
            'bidirectional': True,
            'dropout': CFG.DROPOUT if CFG.NUM_LAYERS > 1 else 0
        }
        
        if arch == 'rnn':
            self.encoder = nn.RNN(**rnn_args)
        elif arch == 'gru':
            self.encoder = nn.GRU(**rnn_args)
        else:
            self.encoder = nn.LSTM(**rnn_args)
            
        if CFG.USE_LAYER_NORM:
            self.encoder_ln = nn.LayerNorm(self.encoder_output_dim)
        
        decoder_input = self.encoder_output_dim
        
        if arch == 'hybrid':
            # Heads for SST8 and SST3
            self.sst8_head = nn.Sequential(
                nn.Linear(decoder_input, CFG.HIDDEN_DIM),
                nn.GELU(),
                nn.Dropout(CFG.DROPOUT),
                nn.Linear(CFG.HIDDEN_DIM, len(SST8_VOCAB))
            )
            self.sst3_head = nn.Sequential(
                 nn.Linear(decoder_input, CFG.HIDDEN_DIM),
                 nn.GELU(),
                 nn.Dropout(CFG.DROPOUT),
                 nn.Linear(CFG.HIDDEN_DIM, len(SST3_VOCAB))
            )
        else:
            self.sst8_head = nn.Linear(decoder_input, len(SST8_VOCAB))
            self.sst3_head = nn.Linear(decoder_input, len(SST3_VOCAB))

        self.criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

    def forward(self, x):
        emb = self.embedding(x) 
        emb = self.embed_dropout(emb)
        if hasattr(self, 'embed_ln'):
            emb = self.embed_ln(emb)
            
        rnn_in = emb
        
        if self.cnn_block is not None:
            # CNN expects (B, C, L)
            cnn_in = emb.permute(0, 2, 1)
            cnn_out = self.cnn_block(cnn_in)
            rnn_in = cnn_out.permute(0, 2, 1)
        
        output, _ = self.encoder(rnn_in)
        
        if hasattr(self, 'encoder_ln'):
            output = self.encoder_ln(output)
            
        logits8 = self.sst8_head(output)
        logits3 = self.sst3_head(output)
        
        return logits8, logits3

    def training_step(self, batch, batch_idx):
        seq, sst8, sst3 = batch
        logits8, logits3 = self(seq)
        loss8 = self.criterion(logits8.reshape(-1, len(SST8_VOCAB)), sst8.reshape(-1))
        loss3 = self.criterion(logits3.reshape(-1, len(SST3_VOCAB)), sst3.reshape(-1))
        total_loss = 0.6 * loss8 + 0.4 * loss3
        self.log('train_loss', total_loss, prog_bar=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        seq, sst8, sst3 = batch
        logits8, logits3 = self(seq)
        loss8 = self.criterion(logits8.reshape(-1, len(SST8_VOCAB)), sst8.reshape(-1))
        loss3 = self.criterion(logits3.reshape(-1, len(SST3_VOCAB)), sst3.reshape(-1))
        total_loss = 0.6 * loss8 + 0.4 * loss3
        self.log('val_loss', total_loss, prog_bar=True)
        return total_loss

    def configure_optimizers(self):
        if self.arch == 'hybrid':
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=self.lr, total_steps=self.trainer.estimated_stepping_batches
            )
            return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}
        else:
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
            return optimizer
