# vision-attention-from-scratch
Vision attention mechanisms from scratch using Python and PyTorch. 



## docs : 

### Download Tin : 

```bash

make download-data

```

### Loading TinyImageNet data : 
```python
for vit.TinyImageNet import TinyImageNet 

train_dataset = tiny.TinyImageNet(root = "......../tiny-imagenet-200" , split = "train" , transform = None ) # split = "train" default value 
val_dataset = tiny.TinyImageNet(root = "......../tiny-imagenet-200" , split = "val" , transform = None )
print(val_dataset[0]) # (data , id_class_as_int)

```