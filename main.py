
from vit import TinyImageNet
from pathlib import Path 


HERE = Path(__file__).resolve().parent
train_dataset = TinyImageNet(root = HERE / "data" / "tiny-imagenet-200" , split = "train") 
i , l = train_dataset[0]

