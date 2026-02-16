
import os

class CFG:
    # Adjust paths for local execution or keep structure
    DATA_DIR = "data" 
    TRAIN_CSV = "train.csv"
    TEST_CSV = "test.csv"
    
    MAX_LEN = 768
    EMBED_DIM = 384
    HIDDEN_DIM = 512
    NUM_LAYERS = 3
    BATCH_SIZE = 32
    LEARNING_RATE = 5e-4
    EPOCHS = 10
    MODEL_ARCH = "hybrid" 
    
    DROPOUT = 0.4
    EMBED_DROPOUT = 0.4
    USE_ATTENTION = False
    USE_LAYER_NORM = True
    LABEL_SMOOTHING = 0.1
    GRADIENT_CLIP = 1.0
    WARMUP_EPOCHS = 25
    USE_AUGMENTATION = True
    
    PROJECT_NAME = "protein-structure-prediction"
    
    # Kaggle specific, can be removed or kept optionally
    KAGGLE_USERNAME = "dharicharan14"
    
    IS_SUBMISSION = False 
