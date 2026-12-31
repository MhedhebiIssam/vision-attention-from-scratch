import torch 
import torch.nn as nn 
        
class PatchEmeneding(nn.Module) : 

    def __init__(self,img_size  = (64,64), patch_size  = (4,4) , in_ch  = 3  , dim = 128  ) : 
        super().__init__()
        self.h , self.w  , self.ph , self.pw = self.validate_embeding(img_size ,patch_size )
        self.in_ch = in_ch
        self.dim = dim 
        self.proj = nn.Conv2d(self.in_ch , self.dim , kernel_size = (self.ph , self.pw) , stride = (self.ph , self.pw))
        self.N = self.ph * self.pw 

    def forward(self,x) : 
        b , c , h , w = x.shape
        assert c == self.in_ch and h == self.h and w == self.w , f"Excpected Image with channels = {self.in_ch} , size = {self.h}x{self.w}"
        return self.proj(x).flatten(2).transpose(1,2)
        
    def validate_embeding(self,img_size , patch_size ) : 
        h,w = None , None 
        if isinstance(img_size , tuple) : 
            h , w  = img_size
        else : 
            h   , w =img_size,img_size
        ph , pw = None ,None
        if isinstance(patch_size , tuple) : 
            ph , pw  = patch_size
        else : 
            ph , pw =patch_size,patch_size
        if (h % ph  != 0 ) or (w % pw != 0 ) : 
            raise ValueEroor(f"image size = {h}x{w} , can be divised into patches with size  = {ph}x{pw}")
        return h , w ,ph , pw 

if __name__ == "__main__" : 
    em = PatchEmeneding(img_size = (64,64))
    x = torch.randn(2,3,64,64)
    y = em(x)
    print(y.shape)