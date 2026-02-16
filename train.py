
# Minimal training script
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from src.config import CFG
from src.dataset import ProteinDataModule
from src.model import Seq2SeqProteinModel

def main():
    pl.seed_everything(42)
    
    # Initialize DataModule
    dm = ProteinDataModule(
        train_path=os.path.join(CFG.DATA_DIR, CFG.TRAIN_CSV), 
        test_path=os.path.join(CFG.DATA_DIR, CFG.TEST_CSV),
        batch_size=CFG.BATCH_SIZE,
        max_len=CFG.MAX_LEN
    )
    
    # Initialize Model
    model = Seq2SeqProteinModel(arch=CFG.MODEL_ARCH, lr=CFG.LEARNING_RATE)
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename='best_model',
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Check for GPU
    accelerator = 'gpu' if pl.accelerator.CUDAAccelerator.is_available() else 'cpu'
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=CFG.EPOCHS,
        accelerator=accelerator,
        devices=1,
        callbacks=[checkpoint_callback, lr_monitor],
        gradient_clip_val=CFG.GRADIENT_CLIP,
        accumulate_grad_batches=2
    )
    
    # Train
    print(f"Starting training with accelerator: {accelerator}")
    # dm.setup('fit') # Called inside fit
    # trainer.fit(model, dm) 
    print("Training setup complete. Put 'train.csv' in 'data/' and uncomment trainer.fit() to train.")

if __name__ == "__main__":
    main()
