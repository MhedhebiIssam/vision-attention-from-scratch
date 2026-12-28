
from pathlib import Path 
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image 




class TinyImageNet(Dataset) : 
    def __init__(self,root,transform=None , split = "train") : 
        self.root = Path(root).resolve()
        self.transform = transform
        self._load_classes()
        if split == "train" : 
            self.samples = list()
            folders = [folder for folder in (self.root / "train"  ).iterdir() if folder.is_dir()]
            for folder in folders : 
                images_files = (folder / "images").rglob("*.JPEG")
                for img_file in images_files : 
                    itm = (self.classes_to_idx[folder.name] , img_file)
                    self.samples.append(itm)

        if split == "val" : 
            self.samples = list()
            val_images = (self.root / "val"  ).rglob("*.JPEG")
            val_annotations_lines = (self.root / "val" / "val_annotations.txt").read_text(encoding="utf-8").splitlines()
            val_annotations = dict()
            for line in val_annotations_lines : 
                line_split = line.split()
                if len(line_split) > 2 : 
                    val_annotations[line_split[0]] = self.classes_to_idx[line_split[1]]
            for val_img_file in val_images : 
                img_name = val_img_file.name 
                itm = (val_annotations[img_name] , val_img_file)
                self.samples.append(itm)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        label , path  = self.samples[idx]
        image = Image.open(path).convert("RGB")  # some images are grayscale
        if self.transform:
            image = self.transform(image)
        return image, label

    def _load_classes(self) : 
        winids_text = self.root / "wnids.txt"
        if not winids_text.exists() : 
            raise FileNotFoundError(f"File not found {winids_text}")
        self.classes_to_idx = { w : i for i , w in enumerate(winids_text.read_text(encoding="utf-8").splitlines()) if len(w) > 0  }







