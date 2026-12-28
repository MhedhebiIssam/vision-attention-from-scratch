
from vit import TinyImageNet
from pathlib import Path 


HERE = Path(__file__).resolve().parent
x = TinyImageNet(root = HERE / "data" / "tiny-imagenet-200" , split = "val") 
        
print(x[0])